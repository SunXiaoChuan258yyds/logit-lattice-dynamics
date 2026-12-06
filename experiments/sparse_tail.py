"""Build and decode four equal-total-size sparse cache panels under the locked protocol."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("distilgpt2", "opt-125m", "pythia-1b")
METHODS = ("uniform_top", "uniform_interval", "prior_top", "prior_trim")
PAIR = np.dtype([("id", "<u2"), ("logp", "<f2")])
HEADER = struct.Struct("<BHf")
ALLOC = 4096



def sha(b):
    return hashlib.sha256(b).hexdigest()


def logprob(z):
    v = np.asarray(z, dtype=np.float64)
    v = v - np.max(v, axis=-1, keepdims=True)
    return v - np.log(np.sum(np.exp(v), axis=-1, keepdims=True))


def share_prior(z):
    avg = np.zeros(z.shape[-1])
    for rows in z:
        avg += np.exp(logprob(rows)).sum(axis=0)
    avg /= np.prod(z.shape[:-1])
    return np.rint(-8 * np.log2(avg)).clip(0, 255).astype(np.uint8).tobytes()


def reference(side, size):
    if not side:
        return np.full(size, 1.0 / size)
    if len(side) != size:
        raise ValueError("Prior does not match vocabulary")
    raw = np.exp2(-np.frombuffer(side, dtype=np.uint8).astype(float) / 8)
    return raw / raw.sum()


def top(x, n):
    # Stable order gives earlier token IDs precedence in every tied comparison.
    return np.argsort(-x, kind="stable")[:n]


def encode(tag, keep, lp, p, r):
    mask = np.ones(len(p), dtype=bool)
    mask[keep] = False
    c = p[mask].sum() / r[mask].sum()
    v = np.empty(len(keep), dtype=PAIR)
    v["id"] = keep
    v["logp"] = lp[keep]
    return HEADER.pack(tag, len(keep), np.log(c)) + v.tobytes(), c


def decode(buf, logr):
    tag, n, logc = HEADER.unpack_from(buf)
    pairs = np.frombuffer(buf, dtype=PAIR, count=n, offset=HEADER.size)
    if tag >= len(METHODS) or len(set(pairs["id"].tolist())) != n:
        raise ValueError("Invalid row")
    v = logr + logc
    v[pairs["id"]] = pairs["logp"]
    return logprob(v)


def interval(lp, p, n):
    order = np.argsort(p, kind="stable")
    m = len(p) - n
    a = np.r_[0.0, np.cumsum(p[order])]
    b = np.r_[0.0, np.cumsum((p * lp)[order])]
    mass = a[m:] - a[:-m]
    j = int(np.argmin(b[m:] - b[:-m] - mass * np.log(mass / m)))
    return np.r_[order[:j], order[j + m:]]


def packet(tag, k, lp, p, r, logr):
    keep = interval(lp, p, k) if tag == 1 else top(p, k)
    best = np.inf
    visited = set()
    for _ in range(9 if tag == 3 else 1):
        support = tuple(sorted(keep.tolist()))
        if support in visited:
            break
        visited.add(support)
        row, c = encode(tag, keep, lp, p, r)
        kl = float(p @ (lp - decode(row, logr)))
        if kl < best:
            best, chosen = kl, row
        if tag == 3:
            keep = top(p * (lp - logr - np.log(c)) - p + c*r, k)
    return chosen, len(visited)


def dataset(cache, model, name, field, manifest):
    with np.load(cache / f"{name}-{model}.npz", allow_pickle=False) as f:
        z = f["scores"]
        docs = f["article_id"]
        pos = f["position"]
    exp = json.loads((ROOT / manifest).read_text(encoding="utf8"))[field]
    if sha(z.tobytes()) != exp:
        raise ValueError("Reference score digest mismatch")
    return z, docs, pos


def panel(cache, out, model):
    z, _, _ = dataset(cache, model, "storage", "clean_scores_sha256", f"results/storage/{model}-run.json")
    if z.shape[:2] != (59, 16):
        raise ValueError("Wrong calibration panel")
    side = share_prior(z)
    del z
    z, docs, pos = dataset(cache, model, "advice", "scores_sha256", f"results/advice/{model}-inference.json")
    n, size = z.shape
    if n != 96 or len(set(docs)) != 48 or not np.array_equal(pos, np.tile([32,64],48)):
        raise ValueError("Wrong evaluation panel")
    results = []
    for tag, method in enumerate(METHODS):
        shared = side if tag >= 2 else b""
        k = ((n * ALLOC - len(shared)) // n - HEADER.size) // PAIR.itemsize
        r = reference(shared, size)
        logr = np.log(r)
        body = bytearray(shared)
        rounds = []
        for target in z:
            lp = logprob(target)
            row, steps = packet(tag, k, lp, np.exp(lp), r, logr)
            body.extend(row)
            rounds.append(steps)
        padding = n * ALLOC - len(body)
        assert 0 <= padding < n * PAIR.itemsize
        body.extend(bytes(padding))
        path = out / f"{model}-{method}.bin"
        path.write_bytes(body)
        disk = path.read_bytes()
        digest = sha(disk)
        rlog = np.log(reference(disk[:len(shared)], size))
        width = HEADER.size + PAIR.itemsize*k
        for i, target in enumerate(z):
            offset = len(shared) + i*width
            lp = logprob(target)
            q = decode(disk[offset:offset+width], rlog)
            results.append(dict(model=model, method=method, essay=str(docs[i]), position=int(pos[i]),
                k=k, shared=len(shared), total_bytes=len(disk), sha256=digest, iterations=rounds[i],
                kl=float(np.exp(lp) @ (lp - q))))
    return results


def summarize(rows):
    summary = {}
    for model in MODELS:
        panel_rows = [r for r in rows if r["model"] == model]
        vectors = {}
        for method in METHODS:
            extract = {(r["essay"], int(r["position"])): float(r["kl"]) for r in panel_rows if r["method"] == method}
            if len(extract) != 96:
                raise ValueError("Expected 96 distinct rows")
            vectors[method] = np.array([[extract[d, i] for i in (32,64)] for d in sorted({key[0] for key in extract})]).mean(axis=1)
        boot = np.random.default_rng(20261206).integers(0,48,(10000,48))
        pairs = {}
        for base, test, goal in (("uniform_top","prior_trim",.10),("prior_top","prior_trim",.05),("uniform_top","uniform_interval",None)):
            gain = vectors[base]-vectors[test]
            ci = np.quantile(gain[boot].mean(axis=1), [.025,.975])
            fraction = float(gain.mean()/vectors[base].mean())
            pairs[base+"__"+test] = dict(gain_nat=float(gain.mean()), fraction=fraction, ci=ci.tolist(),
                passed=None if goal is None else bool(fraction >= goal and ci[0] > 0))
        summary[model] = dict(mean_kl={m:float(x.mean()) for m,x in vectors.items()}, paired=pairs)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=ROOT/"build/strong-cache")
    ap.add_argument("--out", type=Path, default=ROOT/"results/sparse-tail")
    ap.add_argument("--rescore", action="store_true", help="regenerate physical packets from frozen FP32 logits")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table = args.out/"rows.csv"
    if args.rescore:
        rows = []
        for model in MODELS:
            rows.extend(panel(args.cache, args.out, model))
        with table.open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    print(json.dumps(verify_and_summarize(args.out), indent=2))


def verify_and_summarize(out):
    table = out / "rows.csv"
    with table.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    for model in MODELS:
        for method in METHODS:
            subset = [r for r in rows if r["model"] == model and r["method"] == method]
            h = sha((out/f"{model}-{method}.bin").read_bytes())
            assert len(subset)==96 and all(r["sha256"]==h and int(r["total_bytes"])==96*ALLOC for r in subset)
    return summarize(rows)


if __name__ == "__main__":
    main()
