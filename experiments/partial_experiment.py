"""Run the registered Federalist panel with an actual limited-access U4 read loop."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from checkpoint import git_lock
from finite_center import exponential_remainder, probabilities
from partial_bounds import (
    BUDGETS,
    ORDERS,
    decisions,
    prefix_bounds,
    public_info,
    read_codes,
    sequential_primary,
)
from storage_formats import FORMATS, actual, layout, roundtrip
from storage_logits import ROOT, digest, file_sha, write_json

OUT = ROOT / "results/partial"
SOURCE = "0b92fadc9d7afd767eefd27805a20e44417ff26d1fb2f964229f39dcc7b2a65d"


def essays(path):
    raw = path.read_bytes()
    if digest(raw) != SOURCE:
        raise ValueError("Unexpected Federalist source bytes")
    body = raw.decode("utf-8-sig").split("*** END OF THE PROJECT GUTENBERG EBOOK", 1)[0]
    chunks = re.split(r"(?im)^FEDERALIST No\. (\d+)[ \t]*\r?$", body)
    if list(map(int, chunks[1::2])) != list(range(1, 86)):
        raise ValueError("Expected 85 successive numbered essays")
    result, missing = {}, []
    for number, section in zip(chunks[1::2], chunks[2::2]):
        parts = re.split(
            r"To\s+the\s+People\s+of\s+the\s+State\s+of\s+New\s+York:", section, maxsplit=1, flags=re.I
        )
        if len(parts) == 1:
            missing.append(int(number))
        paragraphs = [" ".join(piece.split()) for piece in re.split(r"\r?\n[ \t]*\r?\n", parts[-1])]
        result[int(number)] = "\n".join(s for s in paragraphs if s)
    return result, missing


def packed_payload(block, lo, sc, k):
    step = np.where(sc == 0, 1.0, sc.astype(float))
    codes = (
        np.rint((block - lo.astype(float)[:, None]) / step[:, None])
        .clip(0, 15)
        .astype(np.uint8)
        .ravel()[:k]
    )
    if k % 2:
        codes = np.r_[codes, np.uint8(0)]
    payload = codes[::2] | (codes[1::2] << 4)
    # The final virtual zeros are local alignment padding with zero reference weight.
    return np.pad(payload, (0, (-len(payload)) % 32)).reshape(-1, 32), len(payload)


def evaluate(z, label):
    z = z.astype(float)
    p = probabilities(z)
    a = float(np.float32(np.sum(p * z)))
    centered = z - a
    y = centered.astype(np.float32).astype(float)
    delta = np.abs(y - centered)
    result = {}
    arcs = []
    info = packed = None
    for name in FORMATS:
        if name == "f32":
            observed, size = roundtrip(name, z, None)
            if not np.array_equal(observed, z):
                raise ValueError("F32 storage mismatch")
            kl = hard = bound = 0.0
        else:
            setup, radius = layout(name, y)
            t = radius + delta
            observed, size = roundtrip(name, y, setup)
            error = observed - centered
            kl, hard = actual(p, error, label)
            bound = float(np.sum(p * exponential_remainder(t)))
            if np.max(np.abs(error) - t) > 1e-10 or kl > bound + 1e-10:
                raise ValueError("Physical envelope breach")
            if name == "u4_64":
                info = public_info(p, centered, *setup)
                packed, payload_size = packed_payload(*setup, len(y))
                result["code_bytes"] = payload_size
                result["metadata_bytes"] = 8 * info["g"]
                if payload_size + result["metadata_bytes"] + 1 != size:
                    raise ValueError("Packed byte count mismatch")
        for key, value in [("nbytes", size), ("kl", kl), ("hard", hard), ("tangent", bound)]:
            result[name + "_" + key] = value
    result["vocab"] = len(z)
    result["groups"] = info["g"]
    div = result["u4_64_kl"]
    # Exercise the budget-limited judge independently of the archived fixed-depth replays.
    used = []

    def read_one(i):
        used.append(i)
        return tuple(v[0] for v in read_codes(packed, np.array([i]), info))

    count, state, lo, hi = sequential_primary(info, read_one, 0.01)
    if len(used) != count or not np.array_equal(used, info["orders"][0][:count]):
        raise ValueError("Sequential read log is inconsistent")
    result.update(live_count=count, live_state=state, live_lo=lo, live_hi=hi)
    # The full observer has a separate access path. Its exact value never enters a stop.
    d, e, _ = read_codes(packed, np.arange(info["g"]), info)
    s = info["mass"].sum()
    full = s * np.log1p(e.sum() / s) - d.sum()
    result["full_endpoint"] = full
    if abs(full - div) > 1e-10:
        raise ValueError("Full read did not recover KL")
    for j, order in enumerate(info["orders"]):
        index, lower, upper = prefix_bounds(info, packed, order)
        if np.max(lower - div) > 1e-10 or np.max(div - upper) > 1e-10 or np.any(lower > upper + 1e-10):
            raise ValueError("Invalid partial interval")
        if j == 0 and (
            (count, state) != decisions(lower, upper, 0.01)
            or max(abs(lo - lower[count]), abs(hi - upper[count])) > 1e-10
        ):
            raise ValueError("Live and batched certification disagree")
        arcs.append((index.astype(np.uint16), lower, upper))
    return result, arcs


def output_csv(path, rows):
    with (
        path.open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz,
        io.TextIOWrapper(gz, encoding="utf8", newline="") as stream,
    ):
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    git_lock(args.lock, ROOT / "docs/PARTIAL_PROTOCOL.md")
    corpus, missing = essays(args.text)
    paths = {n: getattr(args, n.replace("-", "_")) for n in ("distilgpt2", "opt-125m", "pythia-1b")}
    tokens = {}
    for name, path in paths.items():
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        tokens[name] = {
            k: tok.encode(body, add_special_tokens=False, truncation=True, max_length=513)
            for k, body in corpus.items()
        }
    all_keys = [k for k in corpus if all(len(rows[k]) == 513 for rows in tokens.values())]
    take = sorted(all_keys, key=lambda k: digest(f"partial-r3:{k:02d}".encode()))[:48]
    if len(take) != 48:
        raise ValueError("Not enough eligible essays")
    take = sorted(take)
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    positions = np.arange(32, 513, 32)
    for name in args.models:
        start = time.perf_counter()
        path = paths[name]
        previous = json.loads((ROOT / f"results/storage/{name}-run.json").read_text(encoding="utf8"))
        if any(file_sha(path / f) != sha for f, sha in previous["model_files_sha256"].items()):
            raise ValueError("Unexpected model bytes")
        torch.cuda.reset_peak_memory_stats()
        net = AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            torch_dtype=torch.float32,
            device_map={"": "cuda"},
            attn_implementation="eager",
            low_cpu_mem_usage=True,
        ).eval()
        idx = torch.tensor(positions - 1, device="cuda")
        records = []
        reads = []
        lows = []
        highs = []
        sha = hashlib.sha256()
        with torch.inference_mode():
            for article in take:
                seq = np.array(tokens[name][article])
                tid = torch.tensor(seq[:-1], device="cuda")[None, :]
                hidden = net.base_model(tid, use_cache=False).last_hidden_state[0, idx].contiguous()
                output = net.get_output_embeddings()(hidden)
                if output.dtype != torch.float32 or not output.isfinite().all():
                    raise ValueError("Unexpected logits")
                scores = output.cpu().numpy()
                sha.update(scores.tobytes())
                for j, position in enumerate(positions):
                    measures, paths_j = evaluate(scores[j], int(seq[position]))
                    records.append(dict(essay=article, position=position, **measures))
                    read, lo, hi = zip(*paths_j)
                    reads.append(np.stack(read))
                    lows.append(np.stack(lo))
                    highs.append(np.stack(hi))
                if len(records) % 192 == 0:
                    print(name, len(records), "rows", flush=True)
        row_path = OUT / f"{name}-rows.csv.gz"
        traces = OUT / f"{name}-paths.npz"
        output_csv(row_path, records)
        np.savez_compressed(traces, query=np.stack(reads), lower=np.stack(lows), upper=np.stack(highs))
        write_json(
            OUT / f"{name}-run.json",
            dict(
                lock=args.lock,
                source_sha256=SOURCE,
                essays_found=len(corpus),
                eligible=len(all_keys),
                essays_used=take,
                missing_salutation=missing,
                positions=positions.tolist(),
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
                fp32_reference=True,
                tf32=False,
                orders=list(ORDERS),
                budgets=list(BUDGETS),
                rows=len(records),
                row_sha256=file_sha(row_path),
                path_sha256=file_sha(traces),
                elapsed_seconds=time.perf_counter() - start,
                peak_gpu_allocated=torch.cuda.max_memory_allocated(),
            ),
        )
        del net, hidden, output, reads, lows, highs
        torch.cuda.empty_cache()
        print("completed", name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lock", required=True)
    ap.add_argument("--text", type=Path, required=True)
    for n in ("distilgpt2", "opt-125m", "pythia-1b"):
        ap.add_argument("--" + n, required=True, type=Path)
    ap.add_argument(
        "--models",
        nargs="+",
        choices=("distilgpt2", "opt-125m", "pythia-1b"),
        default=("distilgpt2", "opt-125m", "pythia-1b"),
    )
    run(ap.parse_args())
