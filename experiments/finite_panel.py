"""Retrospective BF16 box audit on both published full-vocabulary EWT panels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from finite_center import fixed_center, optimize_center, probabilities, range_upper, universal_lower
from probe_rows import POSITIONS
from trajectory import write_csv


ROOT = Path(__file__).resolve().parents[1]
U, TAU = 2.**-8, 2.**-134


def measure(task):
    model, doc, pos, expected_sha, row = task
    actual_sha = hashlib.sha256(row.tobytes()).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError("Input row differs from its public forecast commitment.")
    z = row.astype(np.float64)
    p = probabilities(z)
    record = dict(model=model, doc=doc, position=pos, row_sha=actual_sha)
    center, global_lower, bounds = optimize_center(z, U, TAU, iterations=32)
    universal = universal_lower(z, p, U)
    record.update(opt_a=center, opt_lo=global_lower, opt_hi=bounds.upper)
    for kind, a in (("raw", 0.), ("max", float(z.max())), ("mu", float(np.sum(p*z)))):
        t = U*np.abs(z-a) + TAU
        box = fixed_center(p, t)
        record.update({kind+"_a": a, kind+"_lo": max(universal, box.lower),
                       kind+"_hi": box.upper, kind+"_old": float(.5*np.sum(p*t*t*np.exp(t))),
                       kind+"_range": range_upper(t)})
    return record


def generate(cache, target, workers):
    tasks = []
    for model in ("14m", "70m"):
        with gzip.open(ROOT/f"forecasts/coupling/{model}.csv.gz", "rt") as f:
            committed = {(r["doc"], int(r["position"])): r["row_sha"] for r in csv.DictReader(f)}
        with np.load(cache/f"rows-{model}.npz", allow_pickle=False) as data:
            scores, docs = data["scores"], data["docs"]
        if scores.shape != (48, 4, 50304) or scores.dtype != np.float32:
            raise ValueError("Unexpected clean panel dimensions or dtype.")
        for doc, block in zip(docs, scores):
            for pos, row in zip(POSITIONS, block):
                tasks.append((model, str(doc), pos, committed[str(doc), pos], row))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(measure, tasks, chunksize=4))
    write_csv(target, records)


def summarize(archive):
    with gzip.open(archive, "rt") as f:
        rows = list(csv.DictReader(f))
    result = {}
    for model in ("14m", "70m"):
        chosen = [r for r in rows if r["model"] == model]
        with gzip.open(ROOT/f"forecasts/coupling/{model}.csv.gz", "rt") as f:
            hashes = {(r["doc"], r["position"], r["row_sha"]) for r in csv.DictReader(f)}
        if (len(chosen) != 192 or len(hashes) != 192 or
                {(r["doc"], r["position"], r["row_sha"]) for r in chosen} != hashes):
            raise ValueError("Missing or repeated published panel identity.")
        def field(k):
            return np.array([float(r[k]) for r in chosen])
        for kind in ("raw", "max", "mu", "opt"):
            if np.any(field(kind+"_lo") > field(kind+"_hi") + 2e-13):
                raise ValueError("Inconsistent numerical bounds at "+kind)
        if np.any(field("opt_hi") > field("mu_hi")+2e-13):
            raise ValueError("Upper-bound search omitted weighted center.")
        widths = (field("opt_hi") - field("opt_lo")) / field("opt_hi")
        row = dict(rows=len(chosen), global_relative_width_median=float(np.median(widths)),
                   global_relative_width_max=float(np.max(widths)),
                   center_beats_mu=int(np.sum(field("opt_hi")+1e-12 < field("mu_lo"))),
                   center_beats_max=int(np.sum(field("opt_hi")+1e-12 < field("max_lo"))),
                   center_beats_raw=int(np.sum(field("opt_hi")+1e-12 < field("raw_lo"))))
        for kind in ("raw", "max", "mu", "opt"):
            for side in ("lo", "hi"):
                row[kind+"_"+side+"_mean"] = float(field(kind+"_"+side).mean())
            if kind != "opt":
                row[kind+"_old_mean"] = float(field(kind+"_old").mean())
                row[kind+"_range_mean"] = float(field(kind+"_range").mean())
        result[model] = row
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path,
                        help="Regenerate from rows-{14m,70m}.npz extracted by probe_rows.py")
    parser.add_argument("--archive", type=Path, default=ROOT/"results/finite-center/rows.csv.gz")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.cache:
        generate(args.cache, args.archive, args.workers)
    print(json.dumps(summarize(args.archive), indent=2, allow_nan=False))
