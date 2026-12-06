"""Offline reconstruction of the partial-read byte decisions and paired essay intervals."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from partial_bounds import BUDGETS, ORDERS
from storage_logits import MANIFESTS, ROOT, file_sha, write_json

OUT = ROOT / "results/partial"
FORMATS = ("u4_64", "e4m3fn", "i8", "bf16", "f32")


def gather(v, indices):
    return np.take_along_axis(v, indices[:, None], axis=1)[:, 0]


def estimates(values, counts):
    vals = values.reshape(len(counts.T), 16).mean(axis=1)
    samples = (counts * vals).sum(axis=1) / len(vals)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return dict(mean=float(vals.mean()), lo=float(lo), hi=float(hi))


def score_model(name, checks):
    meta = json.loads((OUT / f"{name}-run.json").read_text(encoding="utf8"))
    csv_path, arc_path = OUT / f"{name}-rows.csv.gz", OUT / f"{name}-paths.npz"
    if file_sha(csv_path) != meta["row_sha256"] or file_sha(arc_path) != meta["path_sha256"]:
        raise ValueError("Input digest mismatch")
    with gzip.open(csv_path, "rt", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    with np.load(arc_path, allow_pickle=False) as file:
        query, lower, upper = (file[k] for k in ("query", "lower", "upper"))
    if [(int(r["essay"]), int(r["position"])) for r in rows] != [
        (i, k) for i in meta["essays_used"] for k in range(32, 513, 32)
    ]:
        raise ValueError("Rows are not paired by essay and position")

    def col(key):
        return np.array([float(r[key]) for r in rows])

    x = {
        metric: np.stack([col(fmt + "_" + metric) for fmt in FORMATS], axis=1)
        for metric in ("kl", "hard", "tangent", "nbytes")
    }
    n = len(rows)
    g = int(rows[0]["groups"])
    cap = g // 4
    vocab = int(rows[0]["vocab"])
    div = x["kl"][:, 0]
    if (
        query.shape != (n, len(ORDERS), cap)
        or upper.shape != (n, len(ORDERS), cap + 1)
        or upper.shape != lower.shape
    ):
        raise ValueError("Invalid trace dimensions")
    if (
        (np.diff(np.sort(query, axis=2), axis=2) == 0).any()
        or query.max() >= g
        or np.min(np.diff(lower, axis=2)) < -1e-13
        or np.max(np.diff(upper, axis=2)) > 1e-13
    ):
        raise ValueError("Repeated or invalid read, or nonnested bound")
    max_excess = max(
        0.0, float(np.max(lower - div[:, None, None])), float(np.max(div[:, None, None] - upper))
    )
    full_error = float(np.max(np.abs(col("full_endpoint") - div)))
    if max(max_excess, full_error) > 1e-10:
        raise ValueError("Invalid interval or full endpoint")
    counts = checks["counts"]
    estimate = lambda v: estimates(v, counts)
    payload = int(rows[0]["code_bytes"])
    metadata = int(rows[0]["metadata_bytes"])
    block_bytes = np.full(g, 32)
    block_bytes[-1] = payload - 32 * (g - 1)
    result = dict(
        essays=len(meta["essays_used"]),
        rows=n,
        groups=g,
        vocabulary=vocab,
        codes_payload_bytes=payload,
        fixed_metadata_bytes=metadata,
        prefix_bounds_checked=int(lower.size),
        max_interval_excess_nat=max_excess,
        max_absolute_full_endpoint_error=full_error,
        budgets={},
    )
    for b in BUDGETS:
        safe = x["tangent"] + (x["tangent"] > 0) * 1e-10 <= b
        safe[:, 0] = False
        fallback = np.where(safe, x["nbytes"], np.inf).argmin(axis=1)
        oracle = np.where(x["kl"] <= b, x["nbytes"], np.inf).argmin(axis=1)
        u4_oracle = np.where(div <= b, 0, fallback)

        def bits(choice):
            return gather(x["nbytes"], choice) * 8 / vocab

        oracle_bits = bits(oracle)
        fallback_bits = bits(fallback)
        u4_oracle_bits = bits(u4_oracle)
        qcell = {
            "all_read_oracle_bits": estimate(oracle_bits),
            "u4_oracle_bits": estimate(u4_oracle_bits),
            "fallback_only_bits": estimate(fallback_bits),
            "orders": {},
            "paired_weighted_minus_mass": {},
        }
        compare = {}
        for j, order in enumerate(ORDERS):
            l = lower[:, j]
            u = upper[:, j]
            accept = u + (u > 0) * 1e-10 <= b
            reject = l > b + 1e-10
            has = (accept | reject).any(axis=1)
            stop = np.where(has, (accept | reject).argmax(axis=1), cap)
            a = gather(accept, stop)
            r = gather(reject, stop)
            unresolved = ~(a | r)
            if order == "weighted" and b == 0.01:
                if not np.array_equal(col("live_count"), stop) or not np.array_equal(
                    [x["live_state"] for x in rows],
                    np.where(a, "accept", np.where(r, "reject", "unresolved")),
                ):
                    raise ValueError(
                        "Replayed primary decision differs from restricted-access live order"
                    )
            chosen = np.where(a, 0, fallback)
            stored = bits(chosen)
            observed = gather(x["kl"], chosen)
            bytes_by_prefix = np.column_stack((np.zeros(n), np.cumsum(block_bytes[query[:, j]], axis=1)))
            codebytes = gather(bytes_by_prefix, stop)
            readfrac = stop / g
            if (
                np.any(observed > b + 1e-10)
                or np.any(a & (div > b + 1e-10))
                or np.any(r & (div < b - 1e-10))
            ):
                raise ValueError("False certification")
            fields = {
                "bits": stored,
                "excess_bits_to_full_oracle": stored - oracle_bits,
                "excess_bits_to_u4_oracle": stored - u4_oracle_bits,
                "saved_bits_vs_fallback": fallback_bits - stored,
                "read_fraction": readfrac,
                "code_bytes_read": codebytes,
                "blocks_read": stop,
                "metadata_plus_code_bytes": metadata + codebytes,
                "metadata_plus_code_fraction_of_full_u4": (metadata + codebytes) / (metadata + payload),
                "resolved_accept": a.astype(float),
                "resolved_reject": r.astype(float),
                "unresolved": unresolved.astype(float),
                "realized_kl": observed,
                "signed_target_excess": gather(x["hard"], chosen),
            }
            entry = {k: estimate(v) for k, v in fields.items()}
            entry["actual_budget_breaches"] = int(np.sum(observed > b))
            entry["counts"] = {
                "accept": int(a.sum()),
                "reject": int(r.sum()),
                "unresolved": int(unresolved.sum()),
            }
            checkpoints = {}
            for label, k in [
                ("none", 0),
                ("one_64", g // 64),
                ("one_16", g // 16),
                ("one_4", cap),
                ("full", g),
            ]:
                if k == g:
                    ca = col("full_endpoint") + 1e-10 <= b
                    cr = col("full_endpoint") > b + 1e-10
                    width = np.zeros(n)
                else:
                    ca, cr, width = accept[:, k], reject[:, k], u[:, k] - l[:, k]
                checkpoints[label] = {
                    "blocks": k,
                    "accept": int(ca.sum()),
                    "reject": int(cr.sum()),
                    "unresolved": int(np.sum(~(ca | cr))),
                    "mean_bracket_width": float(width.mean()),
                    "mean_bits": float(bits(np.where(ca, 0, fallback)).mean()),
                }
            entry["equal_depth"] = checkpoints
            qcell["orders"][order] = entry
            if order in ("weighted", "mass"):
                compare[order] = fields
        for field in ("bits", "read_fraction", "unresolved"):
            qcell["paired_weighted_minus_mass"][field] = estimate(
                compare["weighted"][field] - compare["mass"][field]
            )
        result["budgets"][str(b)] = qcell
    return result


def summarize():
    rng = np.random.default_rng(20261207)
    d = rng.integers(0, 48, size=(4000, 48))
    counts = np.array([np.bincount(i, minlength=48) for i in d])
    results = {name: score_model(name, {"counts": counts}) for name in MANIFESTS}
    primary = [r["budgets"]["0.01"]["orders"]["weighted"] for r in results.values()]
    passes = lambda lim: [
        p["excess_bits_to_full_oracle"]["mean"] <= 0.25 and p["read_fraction"]["mean"] <= lim
        for p in primary
    ]
    p1, p2 = passes(0.25), passes(0.10)
    return {
        "models": results,
        "unit": "essay",
        "draws": 4000,
        "seed": 20261207,
        "predictions": {
            "P1": sum(p1) >= 2,
            "P2": sum(p2) >= 2,
            "P1_cells": dict(zip(MANIFESTS, p1)),
            "P2_cells": dict(zip(MANIFESTS, p2)),
        },
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT / "summary.json")
    args = ap.parse_args()
    write_json(args.out, summarize())
    print(args.out)
