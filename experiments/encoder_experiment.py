"""Stream AG News logits into fixed-byte grid and sparse-tail codecs."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from encoder_grid import RULES, decode_grid, decode_tail, encode_grid, encode_tail, grid
from storage_logits import ROOT, digest, file_sha, write_json

OUT = ROOT / "results/encoder"
SOURCE = "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb"
MODELS = ("distilgpt2", "opt-125m", "pythia-1b")


def documents(path):
    import pyarrow.parquet as pq

    if file_sha(path) != SOURCE:
        raise ValueError("Unexpected AG News test file")
    texts = pq.read_table(path, columns=["text"])["text"].to_pylist()
    if len(texts) != 7600:
        raise ValueError("Unexpected test split size")
    return {digest(t.encode()): t for t in texts}


def clock(f, *args):
    start = time.perf_counter_ns()
    result = f(*args)
    return result, (time.perf_counter_ns() - start) * 1e-6


def row_outputs(z, target):
    from finite_center import probabilities
    from storage_formats import actual, layout, roundtrip

    z = z.astype(float)
    p = probabilities(z)
    lp = np.log(p)
    a = float(np.float32(np.sum(p * z)))
    real = z - a
    y = real.astype(np.float32).astype(float)
    for width in (2, 3, 4):
        info, prep_ms = clock(grid, y, real, p, width)
        by_rule = {}
        for rule in (*RULES, "topk"):
            if rule == "topk":
                size = 1 + 8 * ((len(z) + 63) // 64) + (len(z) * width + 7) // 8
                packet, encode_ms = clock(encode_tail, p, lp, size)
                decoded, decode_ms = clock(decode_tail, packet, len(z))
                err = decoded - lp
                n = pred = None
            else:
                (packet, n, pred), encode_ms = clock(encode_grid, info, rule)
                decoded, decode_ms = clock(decode_grid, packet, len(z))
                err = decoded - real
            kl, hard = actual(p, err, target)
            by_rule[rule] = kl
            if pred is not None and abs(pred - kl) > 1e-10:
                raise ValueError("Scan score differs from packed output KL")
            yield dict(
                width=width,
                rule=rule,
                nbytes=len(packet),
                kl=kl,
                hard=hard,
                packet_sha256=digest(packet),
                prefix=n if n is not None else "",
                pred_kl=pred if pred is not None else "",
                prep_ms=prep_ms if rule != "topk" else 0.0,
                encode_ms=encode_ms,
                decode_ms=decode_ms,
                roundtrip_ms=encode_ms + decode_ms,
            )
        if any(by_rule["exact"] > by_rule[m] + 1e-10 for m in RULES):
            raise ValueError("Optimal code worse than an adjacent choice")
    # Byte-correct common fallback layouts. The physical helper combines encoding and decoding.
    for fmt in ("e4m3fn", "i8", "bf16", "f32"):
        if fmt == "f32":
            setup = None
            prep_ms = 0.0
            v = z
        else:
            (setup, _), prep_ms = clock(layout, fmt, y)
            v = y
        (decoded, size), rt_ms = clock(roundtrip, fmt, v, setup)
        kl, hard = actual(p, decoded - (z if fmt == "f32" else real), target)
        yield dict(
            width=0,
            rule=fmt,
            nbytes=size,
            kl=kl,
            hard=hard,
            packet_sha256="",
            prefix="",
            pred_kl="",
            prep_ms=prep_ms,
            encode_ms="",
            decode_ms="",
            roundtrip_ms=rt_ms,
        )


def run(args):
    import torch
    import transformers
    from checkpoint import git_lock
    from transformers import AutoModelForCausalLM, AutoTokenizer

    git_lock(args.lock, ROOT / "docs/ENCODER_PROTOCOL.md")
    corpus = json.loads(
        subprocess.check_output(
            [args.parquet_python, str(Path(__file__)), "docs", str(args.parquet)],
            env={k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"},
        )
    )
    paths = {name: getattr(args, name.replace("-", "_")) for name in MODELS}
    tokens = {}
    keys = list(corpus)
    for name, path in paths.items():
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        seq = tok(
            [corpus[k] for k in keys],
            add_special_tokens=False,
            truncation=True,
            max_length=65,
            return_attention_mask=False,
        )["input_ids"]
        tokens[name] = dict(zip(keys, seq))
    eligible = [k for k in keys if all(len(d[k]) == 65 for d in tokens.values())]
    take = sorted(sorted(eligible, key=lambda k: digest(("encoder-r3:" + k).encode()))[:128])
    pos = np.arange(8, 65, 8)
    if len(take) != 128:
        raise ValueError("Insufficient eligible news records")
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for name in args.models:
        start = time.perf_counter()
        path = paths[name]
        previous = json.loads((ROOT / f"results/storage/{name}-run.json").read_text(encoding="utf8"))
        if any(file_sha(path / f) != sha for f, sha in previous["model_files_sha256"].items()):
            raise ValueError("Wrong checkpoint bytes")
        torch.cuda.reset_peak_memory_stats()
        net = AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            torch_dtype=torch.float32,
            device_map={"": "cuda"},
            attn_implementation="eager",
            low_cpu_mem_usage=True,
        ).eval()
        idx = torch.tensor(pos - 1, device="cuda")
        sha = hashlib.sha256()
        dest = OUT / f"{name}-rows.csv.gz"
        tmp = dest.with_suffix(".part")
        writer = None
        with (
            tmp.open("wb") as raw,
            gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz,
            io.TextIOWrapper(gz, encoding="utf8", newline="") as f,
            torch.inference_mode(),
        ):
            for di, doc in enumerate(take):
                seq = np.array(tokens[name][doc])
                ids = torch.tensor(seq[:-1], device="cuda")[None, :]
                hidden = net.base_model(ids, use_cache=False).last_hidden_state[0, idx].contiguous()
                output = net.get_output_embeddings()(hidden)
                if output.dtype != torch.float32 or not output.isfinite().all():
                    raise ValueError("Invalid reference logits")
                scores = output.cpu().numpy()
                sha.update(scores.tobytes())
                for j, position in enumerate(pos):
                    for obs in row_outputs(scores[j], int(seq[position])):
                        rec = dict(document=doc, position=position, vocab=len(scores[j]), **obs)
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(rec), lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(rec)
                if (di + 1) % 32 == 0:
                    print(name, di + 1, "documents", flush=True)
        tmp.replace(dest)
        write_json(
            OUT / f"{name}-run.json",
            dict(
                lock=args.lock,
                source_sha256=SOURCE,
                source_rows=7600,
                unique_texts=len(corpus),
                eligible=len(eligible),
                documents=len(take),
                document_ids_sha256=digest("\n".join(take).encode()),
                positions=pos.tolist(),
                tokens_sha256=digest(
                    json.dumps([tokens[name][k] for k in take], separators=(",", ":")).encode()
                ),
                clean_logits_sha256=sha.hexdigest(),
                model=previous["model"],
                revision=previous["revision"],
                model_files_sha256=previous["model_files_sha256"],
                device=torch.cuda.get_device_name(),
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                transformers=transformers.__version__,
                numpy=np.__version__,
                tf32=False,
                reference="float32",
                rows=len(take) * len(pos),
                records=len(take) * len(pos) * 19,
                observations_sha256=file_sha(dest),
                elapsed_seconds=time.perf_counter() - start,
                peak_gpu_allocated=torch.cuda.max_memory_allocated(),
            ),
        )
        del net, hidden, output
        torch.cuda.empty_cache()
        print("completed", name, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "docs":
        sys.stdout.buffer.write(
            json.dumps(documents(Path(sys.argv[2])), ensure_ascii=True).encode("ascii")
        )
    else:
        ap = argparse.ArgumentParser(description=__doc__)
        ap.add_argument("--lock", required=True)
        ap.add_argument("--parquet", type=Path, required=True)
        ap.add_argument("--parquet-python", default=sys.executable)
        for n in MODELS:
            ap.add_argument("--" + n, required=True, type=Path)
        ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
        run(ap.parse_args())
