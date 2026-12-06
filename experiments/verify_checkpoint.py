"""Recompute all checkpoint summary entries from document aggregates using NumPy."""

import csv
import json
from math import isclose
from pathlib import Path
from statistics import fmean

import numpy as np


DIRECTORY = Path(__file__).resolve().parents[1] / "results" / "checkpoint"


def close(x, y):
    if not isclose(x, y, rel_tol=1e-11, abs_tol=1e-11):
        raise AssertionError((x, y))


def main():
    def read(name):
        with (DIRECTORY / name).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    expected = json.loads((DIRECTORY / "summary.json").read_text(encoding="utf-8"))
    predictions = read("predictions.csv")
    measured = read("observations.csv")
    manifests = json.loads((DIRECTORY / "provenance.json").read_text(encoding="utf-8"))
    assert manifests["documents"] == {"inaugural": 32, "newsgroups": 32}
    assert manifests["targets_per_document"] == 16 and len(expected) == 8
    assert len(measured) == len(predictions) == 256
    for a, b in zip(predictions, measured):
        assert (a["doc"], a["source"], a["h"]) == (b["doc"], b["source"], b["h"])
        for key in set(a) & set(b) - {"doc", "source", "h"}:
            close(float(a[key]), float(b[key]))
    for cell in expected:
        observations = [r for r in measured if (r["source"], int(r["h"])) == (cell["source"], cell["h"])]
        assert len({r["doc"] for r in observations}) == 32
        keys = list(cell["metrics"])
        matrix = np.array([[float(r[k]) for k in keys] for r in observations])
        generator = np.random.Generator(np.random.PCG64(1827))
        # One draw of document indices acts on all paired quantities together.
        sampled = np.stack([matrix[generator.integers(0, 32, 32)].mean(axis=0) for _ in range(4000)])
        lower, upper = np.percentile(sampled, [2.5, 97.5], axis=0)
        for i, key in enumerate(keys):
            ref = cell["metrics"][key]
            close(fmean(matrix[:, i]), ref["mean"])
            close(lower[i], ref["lo"])
            close(upper[i], ref["hi"])
        for key, ratio in cell["saturation"].items():
            close(fmean(float(r[key]) for r in observations) / fmean(float(r["plateau"]) for r in observations), ratio)
        close(max(float(r["direct_error"]) for r in observations), cell["max_direct_error"])
        close(max(float(r["exact_bound_violation"]) for r in observations), cell["max_exact_bound_violation"])
        assert cell["max_exact_bound_violation"] < 1e-8 and cell["max_direct_error"] < 2e-8
        criteria = [cell["metrics"][k]["mean"] for k in ("native_strong","native_kl","native_excess")]
        assert cell["specificity_pass"] == (criteria[0] <= 0.01 and criteria[1] < 0.001 and abs(criteria[2]) < 0.002)
        indicate = {k: cell["metrics"][k]["mean"] for k in ("forecast_excess","exact_excess","draw_excess","ensemble_excess")}
        print(cell["source"], cell["h"], " ".join(f"{k}={v:.5f}" for k, v in indicate.items()))
    print("All eight cells and their paired document bootstrap intervals were reproduced.")


if __name__ == "__main__":
    main()
