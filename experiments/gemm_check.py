"""Independent bootstrap reconstruction using document count vectors and scalar sums."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def check(folder):
    saved = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    maxima = []
    rng = np.random.default_rng(314159)
    counts = np.stack([np.bincount(rng.choice(128, 128), minlength=128) for _ in range(4000)]) / 128
    for model, result in saved["models"].items():
        docs = defaultdict(dict)
        with gzip.open(folder / (model + ".csv.gz"), "rt", encoding="utf8") as f:
            for r in csv.DictReader(f):
                key, setting = r["doc"], r["setting"]
                if setting not in docs[key]:
                    docs[key][setting] = defaultdict(list)
                for metric, v in r.items():
                    if metric.startswith(("ce_", "kl_")) and v:
                        docs[key][setting][metric].append(float(v))
        vectors = {(setting, m): np.array([sum(docs[d][setting][m])/16 for d in sorted(docs)])
                   for setting, metrics in next(iter(docs.values())).items() for m in metrics}
        def verify(vector, reference):
            bounds = np.percentile(counts @ vector, (2.5, 97.5))
            maxima.extend(abs(v - reference[k]) for k,v in zip(("mean","low","high"), (vector.mean(), *bounds)))
        for setting, tab in result["settings"].items():
            val = lambda m: vectors[setting,m]
            for p, effects in tab["effects"].items():
                verify(val("ce_"+p)-val("ce_F"), effects["ce"])
                verify(val("kl_"+p), effects["kl"])
            for name, reference in tab["contrasts"].items():
                a, b = name.split("_minus_")
                verify(val("ce_"+a)-val("ce_"+b), reference)
        for name, reference in result["comparisons"].items():
            a, b = name.split("_minus_")
            verify((vectors[a,"ce_N"]-vectors[a,"ce_F"])-(vectors[b,"ce_N"]-vectors[b,"ce_F"]), reference)
    if max(maxima) > 3e-12:
        raise AssertionError(max(maxima))
    print(f"{len(maxima)} aggregate values agree; maximum absolute discrepancy {max(maxima):.3g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=Path(__file__).resolve().parents[1]/"results/gemm")
    check(ap.parse_args().input)
