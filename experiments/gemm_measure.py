"""Measure full-vocabulary CUDA output heads on a preregistered document sample."""
import argparse
import csv
import gc
import gzip
import io
import json
import re
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
import transformers
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from checkpoint import CORPORA, POSITIONS, digest, document_key, git_lock, load_archive
from probe_rows import MODELS

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ("natural", "centered", "padded_zero", "padded_512", "centered_512")
PATHS = ("F", "C", "O", "OC", "N", "Cmean", "Cmax")


def tokens_for_panel(tokenizers, cache):
    with (ROOT / "results/checkpoint/predictions.csv").open(newline="") as f:
        excluded = {r["doc"] for r in csv.DictReader(f) if r["source"] == "newsgroups"}
    if len(excluded) != 32:
        raise ValueError("Prior panel changed")
    raw = load_archive("newsgroups", cache)
    docs = []
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        members = {m.name.removeprefix("./"): m for m in archive.getmembers()
                   if m.isfile() and re.fullmatch(r"(?:\./)?20news-bydate-test/[^/]+/\d+", m.name)}
        choices = sorted((digest(("lattice-native-gemm-v1|" + p).encode()), p)
                         for p in members if document_key(p) not in excluded)
        for key, path in choices:
            with archive.extractfile(members[path]) as stream:
                body = stream.read().decode("latin1").replace("\r\n", "\n").replace("\r", "\n").partition("\n\n")[2]
            ids = {name: tokenizer.encode(body, add_special_tokens=False, truncation=True, max_length=129)
                   for name, tokenizer in tokenizers.items()}
            if all(len(x) == 129 for x in ids.values()):
                docs.append((key, ids))
            if len(docs) == 128:
                break
    if len(docs) != 128:
        raise ValueError("Insufficient eligible documents")
    return docs


def head_variants(w):
    centered = w - w.mean(0)
    padded = functional.pad(w, (0, 16))
    shifted = padded.clone()
    shifted[:, -16] = 512.
    variants = (w, centered, padded, shifted, shifted - shifted.mean(0))
    return [(v, v.bfloat16(), v.bfloat16().float()) for v in variants]


def product(h, w, bias):
    out = torch.mm(h, w.T)
    if bias is not None:
        out = out + bias.to(out.dtype)
    return out


def readout(z, target, reference_logp):
    logp = torch.log_softmax(z.double(), dim=-1)
    loss = -logp.gather(1, target[:, None]).squeeze(1)
    kl = (reference_logp.exp() * (reference_logp - logp)).sum(dim=1)
    return loss, kl


def measure_setting(h, weights, bias, targets, natural):
    w, wb, widened = weights
    hb = h.bfloat16()
    f = product(h, w, bias)
    o = product(hb.float(), widened, None if bias is None else bias.bfloat16().float())
    native = product(hb, wb, bias)
    if not native.is_cuda or native.dtype != torch.bfloat16:
        raise AssertionError("Native path must return a CUDA BF16 product")
    candidates = dict(F=f, C=f.bfloat16(), O=o, OC=o.bfloat16(), N=native)
    ref = torch.log_softmax(f.double(), dim=-1)
    avg = f.mean(dim=-1)
    if natural:
        candidates["Cmean"] = (f - avg[:, None]).bfloat16()
        candidates["Cmax"] = (f - f.amax(dim=-1, keepdim=True)).bfloat16()
    stats = {"mean": avg.double(), "span": (f.amax(dim=-1) - f.amin(dim=-1)).double(),
             "maxabs": f.abs().amax(dim=-1).double()}
    _, exponents = torch.frexp(avg.abs().double())
    spacing = torch.ldexp(torch.ones_like(avg, dtype=torch.float64), torch.clamp(exponents - 8, min=-133))
    stats["spacing"] = torch.where(avg == 0., torch.full_like(spacing, 2.**-133), spacing)
    for key, z in candidates.items():
        stats["ce_" + key], stats["kl_" + key] = readout(z, targets, ref)
    stats["native_oc_unequal"] = (native != candidates["OC"]).double().mean(dim=-1)
    array = torch.stack(list(stats.values()), dim=1).cpu().numpy()
    return [dict(zip(stats, row)) for row in array]


def measure_model(name, directory, docs, out):
    clock = time.perf_counter()
    hashes = {k: digest((directory / k).read_bytes()) for k in ("model.safetensors", "config.json", "tokenizer.json")}
    if hashes["model.safetensors"] != MODELS[name][1]:
        raise ValueError("Unexpected weight digest")
    model = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True, torch_dtype=torch.float32,
                                                attn_implementation="eager").cuda().eval()
    head = model.get_output_embeddings()
    w, bias = head.weight, head.bias
    if w.dtype != torch.float32 or not w.is_cuda:
        raise AssertionError("FP32 CUDA reference required")
    weight_keys = [k for k, p in model.named_parameters(remove_duplicate=False) if p is w]
    with safe_open(directory / "model.safetensors", framework="pt", device="cpu") as f:
        storage = {k: f.get_slice(k).get_dtype() for k in weight_keys if k in f.keys()}
    if not storage:
        raise AssertionError("Unable to identify output weights in original archive")
    variants = head_variants(w)
    meta = dict(revision=MODELS[name][0], file_sha256=hashes, stored_head_dtypes=storage,
                loaded_head_weight=str(w.dtype), head_class=type(head).__name__, head_bias=bias is not None,
                fraction_of_head_exactly_BF16=float((w == w.bfloat16().float()).double().mean()),
                head_shape=list(w.shape), configured_dtype=str(model.config.to_dict().get("torch_dtype")),
                actual_hidden_dtype=None, native_dtypes=["torch.bfloat16"] * 3, settings=list(SETTINGS))
    positions = torch.tensor(POSITIONS, device="cuda")
    rows = []
    for doc_index, (doc, data) in enumerate(docs):
        seq = torch.tensor(data[name], device="cuda")
        input_ids = seq[:-1].unsqueeze(0)
        targets = seq[positions]
        all_h = model.gpt_neox(input_ids, use_cache=False).last_hidden_state
        h = all_h[0, positions - 1].contiguous()
        padded = functional.pad(h, (0, 16))
        padded[:, -16] = 1.
        meta["actual_hidden_dtype"] = str(h.dtype)
        if doc_index == 0:
            entire = model(input_ids, use_cache=False).logits
            meta["ordinary_fp32_output_dtype"] = str(entire.dtype)
            canonical = -torch.log_softmax(entire[0, positions - 1].double(), -1).gather(1, targets[:, None]).flatten()
        for setting, weights in zip(SETTINGS, variants):
            metrics = measure_setting(h if setting in SETTINGS[:2] else padded, weights, bias, targets, setting == "natural")
            if setting == "natural" and doc_index == 0:
                vals = np.array([r["ce_F"] for r in metrics])
                meta["ordinary_vs_isolated_max_abs_ce"] = float(np.max(np.abs(vals - canonical.cpu().numpy())))
            for pos, values in zip(POSITIONS, metrics):
                rows.append(dict(doc=doc, position=pos, setting=setting, **values))
    dest = out / (name + ".csv.gz")
    columns = list(rows[0])
    with dest.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    torch.cuda.synchronize()
    meta.update(seconds=time.perf_counter()-clock, peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                observations_sha256=digest(dest.read_bytes()))
    return meta


def run(args):
    git_lock(args.lock, ROOT / "docs/GEMM_PREREG.md")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native CUDA BF16 required")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cudnn.allow_tf32 = False
    dirs = dict(zip(MODELS, (args.small, args.large)))
    tokenizers = {n: AutoTokenizer.from_pretrained(p, local_files_only=True) for n, p in dirs.items()}
    docs = tokens_for_panel(tokenizers, args.cache)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(protocol_lock=args.lock, selection_sha256=digest("\n".join(k for k, _ in docs).encode()),
                archive_sha256=CORPORA["newsgroups"][1], same_token_ids_for_all_docs=all(
                    ids["14m"] == ids["70m"] for _, ids in docs), torch=str(torch.__version__),
                transformers=transformers.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                float32_precision=torch.get_float32_matmul_precision(), tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                reduced_bf16=bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
                model_results={})
    for name, directory in dirs.items():
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
            meta["model_results"][name] = measure_model(name, directory, docs, args.out)
        (args.out / "provenance.json").write_text(json.dumps(meta, sort_keys=True, indent=2)+"\n", encoding="utf8")
        print("Completed", name, flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--small", type=Path, required=True)
    ap.add_argument("--large", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--lock", required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "results/gemm")
    run(ap.parse_args())
