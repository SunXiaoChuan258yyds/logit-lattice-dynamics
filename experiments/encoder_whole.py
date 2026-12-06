"""Whole-grid sweep for the fixed 32-document U4 control, with direct packet rescoring."""

import argparse
import csv
import gzip
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np

from encoder_experiment import MODELS, OUT, clock
from encoder_grid import decode_grid, encode_grid, grid
from storage_logits import ROOT, digest, file_sha, write_json


def anchored_prefix(v):
    # Keep each ordinary sequential sum short. Use compensated sums for block offsets.
    chunks = np.pad(v, (0, (-len(v)) % 256)).reshape(-1, 256)
    inner = np.cumsum(chunks, axis=1)
    totals = chunks.sum(axis=1)
    offs = np.empty(len(totals))
    s = error = 0.0
    for i, value in enumerate(totals):
        offs[i] = s
        corrected = value - error
        new = s + corrected
        error = (new - s) - corrected
        s = new
    return np.r_[0.0, (inner + offs[:, None]).ravel()[: len(v)]]


def whole(info, p, real, objective):
    k = info["k"]
    levels = (1 << info["bits"]) - 1
    step = np.repeat(info["scales"].astype(float), 64)[:k]
    start = np.repeat(info["first"].astype(float), 64)[:k] - real
    moving = np.flatnonzero(step > 0)
    w = step[moving]
    m = len(w) * levels
    if not m:
        packet, n, _ = encode_grid(info, "nearest")
        val = objective(p, decode_grid(packet, k) - real, 0)[0]
        return packet, dict(
            transitions=0,
            prefix=0,
            scan_value=val,
            direct_value=val,
            candidate_count=1,
            scan_disagreement=0.0,
            first_adjacent_prefix=0,
            last_adjacent_prefix=0,
        )
    elo = start[moving, None] + w[:, None] * np.arange(levels)
    key = elo + np.log(np.expm1(w) / w)[:, None]
    order = np.argsort(key.ravel(), kind="stable")
    ranks = np.empty(m, dtype=np.int32)
    ranks[order] = np.arange(1, m + 1, dtype=np.int32)
    low = info["low"][moving].astype(int)
    high = info["high"][moving].astype(int)
    starts = np.arange(len(moving)) * levels
    required = starts[low > 0] + low[low > 0] - 1
    forbidden = starts[high < levels] + high[high < levels]
    first = int(ranks[required].max()) if len(required) else 0
    last = int(ranks[forbidden].min()) - 1 if len(forbidden) else m
    coordinate = moving[order // levels]
    exp_inc = (p[moving] * np.expm1(w))[:, None] * np.exp(elo)
    z0 = np.sum(p * np.exp(start))
    c0 = np.sum(p * start)
    norms = z0 + anchored_prefix(exp_inc.ravel()[order])
    means = c0 + anchored_prefix(p[coordinate] * step[coordinate])
    vals = np.log(norms) - means
    ix = int(np.argmin(vals))
    candidates = set(np.clip(ix + np.arange(-3, 4), 0, m).tolist())
    # Directly rescore a representative from each of the best near-minimizing 1024-step blocks.
    block = 1024
    buff = np.pad(vals, (0, (-len(vals)) % block), constant_values=np.inf).reshape(-1, block)
    loc = buff.argmin(axis=1) + np.arange(len(buff)) * block
    for j in loc[np.argsort(vals[loc], kind="stable")[:12]]:
        if vals[j] - vals[ix] < 1e-9:
            candidates.add(int(j))
    head = (
        bytes([info["bits"]]) + np.stack((info["first"], info["scales"]), axis=1).astype("<f4").tobytes()
    )
    best = None
    for j in sorted(candidates):
        codes = np.bincount(coordinate[:j], minlength=k).astype(np.uint8)
        if codes.max() > levels:
            raise ValueError("Nonmonotone coordinate sweep")
        bits = ((codes[:, None] >> np.arange(info["bits"], dtype=np.uint8)) & 1).ravel()
        packet = head + np.packbits(bits, bitorder="little").tobytes()
        val = objective(p, decode_grid(packet, k) - real, 0)[0]
        if best is None or val < best[0]:
            best = val, j, packet
    val, j, packet = best
    if abs(val - vals[ix]) > 1e-10:
        raise ValueError("Direct whole-grid score differs from sweep")
    return packet, dict(
        transitions=m,
        prefix=j,
        scan_value=vals[ix],
        direct_value=val,
        candidate_count=len(candidates),
        scan_disagreement=abs(val - vals[ix]),
        first_adjacent_prefix=first,
        last_adjacent_prefix=last,
    )


def half_tail(p, lp, nbytes):
    n = (nbytes - 7) // 4
    ix = np.argsort(-p, kind="stable")
    keep = ix[:n]
    rest = ix[n:]
    v = np.empty(n, dtype=[("index", "<u2"), ("value", "<f2")])
    v["index"] = keep
    v["value"] = lp[keep]
    blob = struct.pack("<BHf", 129, n, float(np.log(p[rest].sum() / len(rest)))) + v.tobytes()
    blob += bytes(nbytes - len(blob))
    _, retained, tail = struct.unpack_from("<BHf", blob)
    rec = np.frombuffer(blob, dtype=v.dtype, count=retained, offset=7)
    row = np.full(len(p), tail, dtype=float)
    row[rec["index"]] = rec["value"]
    return blob, row


def fallback_packets(z, p, real, y, target):
    import torch
    from storage_formats import actual, layout, roundtrip

    out = {}
    for tag, fmt in [(1, "e4m3fn"), (2, "i8"), (3, "bf16"), (4, "f32")]:
        setup = layout(fmt, y)[0] if fmt != "f32" else None
        decoded, size = roundtrip(fmt, (z if fmt == "f32" else y), setup)
        if fmt == "e4m3fn":
            scaled, exponent = setup
            raw = (
                torch.from_numpy(scaled.astype(np.float32))
                .cuda()
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
                .cpu()
                .numpy()
            )
            body = struct.pack("<h", exponent) + raw.tobytes()
        elif fmt == "i8":
            body = (
                struct.pack("<f", setup)
                + np.rint(y / (setup or 1.0)).clip(-127, 127).astype(np.int8).tobytes()
            )
        elif fmt == "bf16":
            body = (
                torch.from_numpy(y.astype(np.float32))
                .cuda()
                .bfloat16()
                .view(torch.int16)
                .cpu()
                .numpy()
                .astype("<i2")
                .tobytes()
            )
        else:
            body = z.astype("<f4").tobytes()
        packet = bytes([tag]) + body
        if len(packet) != size:
            raise ValueError("Fallback byte mismatch")
        kl, hard = actual(p, decoded - (z if fmt == "f32" else real), target)
        out[fmt] = (digest(packet), kl, hard)
    return out


def write_csv(path, rows):
    with (
        path.open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz,
        io.TextIOWrapper(gz, encoding="utf8", newline="") as f,
    ):
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from checkpoint import git_lock
    from finite_center import probabilities
    from storage_formats import actual

    git_lock(args.lock, ROOT / "docs/ENCODER_FULL_GRID_ADDENDUM.md")
    corpus = json.loads(
        subprocess.check_output(
            [
                args.parquet_python,
                str(ROOT / "experiments/encoder_experiment.py"),
                "docs",
                str(args.parquet),
            ],
            env={k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"},
        )
    )
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for name in args.models:
        start_time = time.perf_counter()
        seen = {}
        df = OUT / f"{name}-rows.csv.gz"
        main = json.loads((OUT / f"{name}-run.json").read_text(encoding="utf8"))
        if file_sha(df) != main["observations_sha256"]:
            raise ValueError("Wrong original panel observations")
        with gzip.open(df, "rt", encoding="utf8") as f:
            for r in csv.DictReader(f):
                if r["width"] in ("0", "4"):
                    seen[r["document"], int(r["position"]), r["rule"]] = r
        docs = sorted(set(k[0] for k in seen))
        panel = set(sorted(docs, key=lambda k: digest(("encoder-r3:" + k).encode()))[:32])
        path = getattr(args, name.replace("-", "_"))
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        net = AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            torch_dtype=torch.float32,
            device_map={"": "cuda"},
            attn_implementation="eager",
            low_cpu_mem_usage=True,
        ).eval()
        pos = np.arange(8, 65, 8)
        idx = torch.tensor(pos - 1, device="cuda")
        recs = []
        common = []
        max_common = 0.0
        import hashlib

        score_hash = hashlib.sha256()
        with torch.inference_mode():
            for di, doc in enumerate(docs):
                seq = np.array(
                    tok.encode(corpus[doc], add_special_tokens=False, truncation=True, max_length=65)
                )
                ids = torch.tensor(seq[:-1], device="cuda")[None, :]
                hidden = net.base_model(ids, use_cache=False).last_hidden_state[0, idx].contiguous()
                scores = net.get_output_embeddings()(hidden).cpu().numpy()
                score_hash.update(scores.tobytes())
                for j, position in enumerate(pos):
                    z = scores[j].astype(float)
                    p = probabilities(z)
                    a = float(np.float32(np.sum(p * z)))
                    real = z - a
                    y = real.astype(np.float32).astype(float)
                    label = int(seq[position])
                    lp = np.log(p)
                    hashes = fallback_packets(z, p, real, y, label)
                    digest_row = dict(document=doc, position=position)
                    for fmt, (sha, kl, hard) in hashes.items():
                        ref = seen[doc, position, fmt]
                        max_common = max(
                            max_common, abs(kl - float(ref["kl"])), abs(hard - float(ref["hard"]))
                        )
                        digest_row[fmt] = sha
                    common.append(digest_row)
                    if doc not in panel:
                        continue
                    g = grid(y, real, p, 4)
                    ap, _, _ = encode_grid(g, "exact")
                    aa = decode_grid(ap, len(p))
                    rn, _, _ = encode_grid(g, "nearest")
                    if (
                        digest(ap) != seen[doc, position, "exact"]["packet_sha256"]
                        or digest(rn) != seen[doc, position, "nearest"]["packet_sha256"]
                    ):
                        raise ValueError("Original adjacent or nearest packet changed")
                    (packet, trace), ms = clock(whole, g, p, real, actual)
                    w = decode_grid(packet, len(p))
                    kw, hw = actual(p, w - real, label)
                    ka, ha = actual(p, aa - real, label)
                    (hp, hs), sparse_ms = clock(half_tail, p, lp, len(packet))
                    hk, hh = actual(p, hs - lp, label)
                    if len(ap) != len(packet) or kw > ka + 1e-10:
                        raise ValueError("Whole-grid feasibility failure")
                    shift = w - aa
                    out = (w - real < g["lower"]) | (w - real > g["upper"])
                    ref = seen[doc, position, "nearest"]
                    dense = seen[doc, position, "topk"]
                    recs.append(
                        dict(
                            document=doc,
                            position=position,
                            nbytes=len(packet),
                            vocabulary=len(z),
                            whole_kl=kw,
                            whole_hard=hw,
                            adjacent_kl=ka,
                            adjacent_hard=ha,
                            nearest_kl=ref["kl"],
                            nearest_hard=ref["hard"],
                            topk32_kl=dense["kl"],
                            topk32_hard=dense["hard"],
                            topk16_kl=hk,
                            topk16_hard=hh,
                            outside_adjacent=int(out.sum()),
                            outside_p_mass=float(p[out].sum()),
                            shift_span=float(np.ptp(shift)),
                            whole_sha256=digest(packet),
                            topk16_sha256=digest(hp),
                            whole_ms=ms,
                            topk16_roundtrip_ms=sparse_ms,
                            **trace,
                        )
                    )
                if (di + 1) % 64 == 0:
                    print(name, "whole-grid replay", di + 1, flush=True)
        if (
            max_common > 1e-10
            or score_hash.hexdigest() != main["clean_logits_sha256"]
            or len(recs) != 256
        ):
            raise ValueError("Panel or fallback replay mismatch")
        wpath = OUT / f"{name}-whole.csv.gz"
        cpath = OUT / f"{name}-fallback-digests.csv.gz"
        write_csv(wpath, recs)
        write_csv(cpath, common)
        write_json(
            OUT / f"{name}-whole-run.json",
            dict(
                lock=args.lock,
                documents=len(panel),
                rows=len(recs),
                hash_ranked_document_ids=sorted(
                    panel, key=lambda k: digest(("encoder-r3:" + k).encode())
                ),
                all_fallback_rows=len(common),
                max_fallback_metric_error=max_common,
                clean_logits_sha256=score_hash.hexdigest(),
                whole_sha256=file_sha(wpath),
                fallback_digests_sha256=file_sha(cpath),
                elapsed_seconds=time.perf_counter() - start_time,
            ),
        )
        del net, hidden
        torch.cuda.empty_cache()
        print("completed whole", name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lock", required=True)
    ap.add_argument("--parquet", type=Path, required=True)
    ap.add_argument("--parquet-python", default=sys.executable)
    for n in MODELS:
        ap.add_argument("--" + n, required=True, type=Path)
    ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    run(ap.parse_args())
