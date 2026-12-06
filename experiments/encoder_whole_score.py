"""Rebuild the 32-document whole-grid control and sparse FP16 equal-byte comparator."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from storage_logits import MANIFESTS, ROOT, digest, file_sha, write_json

OUT = ROOT / "results/encoder"


def summarize():
    refs = None
    models = {}
    draws = np.random.default_rng(20261208).integers(0, 32, (4000, 32))
    for model in MANIFESTS:
        run = json.loads((OUT / f"{model}-whole-run.json").read_text(encoding="utf8"))
        path = OUT / f"{model}-whole.csv.gz"
        fall = OUT / f"{model}-fallback-digests.csv.gz"
        if file_sha(path) != run["whole_sha256"] or file_sha(fall) != run["fallback_digests_sha256"]:
            raise ValueError("Whole-grid source mismatch")
        with gzip.open(fall, "rt", encoding="utf8") as f:
            all_rows = list(csv.DictReader(f))
        for row in all_rows:
            for fmt in ("i8", "e4m3fn", "bf16", "f32"):
                if len(row[fmt]) != 64 or int(row[fmt], 16) < 0:
                    raise ValueError("Invalid fallback digest")
        full_docs = {r["document"] for r in all_rows}
        expect = sorted(full_docs, key=lambda k: digest(("encoder-r3:" + k).encode()))[:32]
        if len(full_docs) != 128 or len(all_rows) != 1024 or expect != run["hash_ranked_document_ids"]:
            raise ValueError("Incorrect prefixed document subset")
        with gzip.open(path, "rt", encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        keys = [(r["document"], int(r["position"])) for r in rows]
        if keys != [(k, i) for k in sorted(expect) for i in range(8, 65, 8)] or (
            refs is not None and refs != keys
        ):
            raise ValueError("Unpaired or missing records")
        refs = keys

        def col(key):
            return np.array([float(r[key]) for r in rows])

        def est(x):
            doc = x.reshape(32, 8).mean(axis=1)
            lower, upper = np.quantile(doc[draws].mean(axis=1), [0.025, 0.975])
            return dict(mean=float(doc.mean()), lo=float(lower), hi=float(upper))

        def stats(method):
            k = col(method + "_kl")
            h = col(method + "_hard")
            return dict(
                kl=est(k),
                hard=est(h),
                max_kl=float(k.max()),
                passes={str(b): int((k <= b).sum()) for b in (0.002, 0.01, 0.03)},
                whole_minus_target=est(col("whole_hard") - h),
                kl_minus_whole=est(k - col("whole_kl")),
            )

        ka, kw = col("adjacent_kl"), col("whole_kl")
        sep = ka - kw
        in_window = (col("first_adjacent_prefix") <= col("prefix")) & (
            col("prefix") <= col("last_adjacent_prefix")
        )
        if not np.array_equal(in_window, col("outside_adjacent") == 0):
            raise ValueError(
                "Global prefix/bracket membership disagrees with direct decoded coordinates"
            )
        if np.min(sep) < -1e-10 or np.max(col("scan_disagreement")) > 1e-10:
            raise ValueError("Whole-grid control failed")
        models[model] = dict(
            rows=len(rows),
            methods={r: stats(r) for r in ("whole", "adjacent", "nearest", "topk32", "topk16")},
            count_separated_above_1e_minus10=int(np.sum(sep > 1e-10)),
            max_adjacent_minus_whole_kl=float(sep.max()),
            count_nonadjacent=int(np.sum(col("outside_adjacent") > 0)),
            count_within_adjacent=int(np.sum(col("outside_adjacent") == 0)),
            count_same_shift=int(np.sum(col("shift_span") <= 1e-12)),
            mean_outside_coordinates=float(col("outside_adjacent").mean()),
            mean_outside_probability=float(col("outside_p_mass").mean()),
            additional_u4_passes=int(np.sum((kw <= 0.01) & (ka > 0.01))),
            max_direct_scan_discrepancy=float(col("scan_disagreement").max()),
            median_whole_search_pack_check_ms=float(np.median(col("whole_ms"))),
            median_topk16_roundtrip_ms=float(np.median(col("topk16_roundtrip_ms"))),
            min_transitions=int(col("transitions").min()),
            max_transitions=int(col("transitions").max()),
        )
    return dict(models=models, unit="document", draws=4000, seed=20261208, subset_n=32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT / "whole-summary.json")
    args = ap.parse_args()
    write_json(args.out, summarize())
    print(args.out)
