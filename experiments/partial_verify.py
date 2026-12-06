"""Independently recompute all primary point forecasts and check every archived interval."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from storage_logits import MANIFESTS, ROOT, write_json


def audit(summary):
    folder = ROOT / "results/partial"
    report = {}
    for model in MANIFESTS:
        with gzip.open(folder / f"{model}-rows.csv.gz", "rt", encoding="utf8") as stream:
            rows = list(csv.DictReader(stream))
        with np.load(folder / f"{model}-paths.npz") as arrays:
            query, lower, upper = (arrays[k] for k in ("query", "lower", "upper"))
        stored_bits, extra_bits, read_fraction, bytes_read, passed = [], [], [], [], 0
        for row, blocks, lows, highs in zip(rows, query, lower, upper):
            actual = float(row["u4_64_kl"])
            groups = int(row["groups"])
            assert (lows <= actual + 1e-10).all() and (highs >= actual - 1e-10).all()
            assert abs(actual - float(row["full_endpoint"])) < 1e-10
            passed += lows.size
            used = len(blocks[0])
            selected_u4 = False
            for j, (l, u) in enumerate(zip(lows[0], highs[0])):
                if u + (1e-10 if u > 0 else 0) <= 0.01:
                    selected_u4, used = True, j
                    break
                if l > 0.01 + 1e-10:
                    used = j
                    break
            assert int(row["live_count"]) == used
            sizes = []
            fallback = []
            for fmt in ("u4_64", "e4m3fn", "i8", "bf16", "f32"):
                size = int(row[f"{fmt}_nbytes"])
                if float(row[f"{fmt}_kl"]) <= 0.01:
                    sizes.append(size)
                bound = float(row[f"{fmt}_tangent"])
                if fmt != "u4_64" and bound + (1e-10 if bound else 0) <= 0.01:
                    fallback.append(size)
            cost = int(row["u4_64_nbytes"]) if selected_u4 else min(fallback)
            factor = 8 / int(row["vocab"])
            stored_bits.append(factor * cost)
            extra_bits.append(factor * (cost - min(sizes)))
            read_fraction.append(used / groups)
            bytes_read.append(
                sum(min(32, int(row["code_bytes"]) - 32 * int(g)) for g in blocks[0, :used])
            )
        cell = summary["models"][model]["budgets"]["0.01"]["orders"]["weighted"]
        for field, values in [
            ("bits", stored_bits),
            ("excess_bits_to_full_oracle", extra_bits),
            ("read_fraction", read_fraction),
            ("code_bytes_read", bytes_read),
        ]:
            assert abs(sum(values) / len(values) - cell[field]["mean"]) < 1e-10
        report[model] = {
            "primary_rows_replayed": len(rows),
            "prefix_brackets_checked": passed,
            "distinct_live_stops_verified": len(rows),
        }
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", type=Path, default=ROOT / "results/partial/summary.json")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = audit(json.loads(args.summary.read_text(encoding="utf8")))
    if args.out:
        write_json(args.out, result)
    print(json.dumps(result, indent=2))
