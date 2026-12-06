"""Reconstruct the preregistered endpoints directly from the compressed document records."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np


SEEDS = [17011, 17021, 17027, 17033, 17041, 17047]
STEPS = [0, 1, 2, 4, 8, 16, 32, 64, 128]
CORPORA = ("brown", "movie_reviews")
ARMS = ["float-0", "shared-0.125", "independent-0.125", "fixed-0.125",
        "shared-12", "independent-12", "fixed-12"]


def bootstrap(matrix):
    rng = np.random.default_rng(88113)
    s, d = matrix.shape
    seed_draws = rng.choice(s, (4000, s))
    doc_draws = rng.choice(d, (4000, d))
    both = np.array([matrix[np.ix_(i, j)].mean() for i, j in zip(seed_draws, doc_draws)])
    return np.percentile(both, [2.5, 97.5])


def run(out):
    reported = json.loads((out / "summary.json").read_text())
    global_max_error = 0.
    flags = {}
    for arm in ARMS:
        rv = {}
        for seed in SEEDS:
            with gzip.open(out / f"{seed}-{arm}.csv.gz", "rt", newline="") as stream:
                for row in csv.DictReader(stream):
                    key = (seed, row["source"], row["split"], row["document"], int(row["step"]))
                    if key in rv:
                        raise ValueError(f"Duplicate {key}")
                    values = {k: float(v) for k, v in row.items() if k not in ("document", "source", "split", "step")}
                    if not all(np.isfinite(v) for v in values.values()):
                        raise ValueError(f"Nonfinite {key}")
                    if values["draw"] + 1e-12 < values["mixture"]:
                        raise ValueError(f"Jensen check failed {key}")
                    if arm.startswith(("fixed", "float")) and values["draw"] != values["mixture"]:
                        raise ValueError(f"Deterministic readouts differ {key}")
                    rv[key] = values
        if len(rv) != 6 * 2 * 36 * 9:
            raise ValueError("Unexpected count for " + arm)
        flags[arm] = {}
        for domain in CORPORA:
            cat = reported[arm][domain]
            def stack(split, field, step):
                docs = sorted({d for _, source, group, d, _ in rv if source == domain and group == split})
                if len(docs) != (12 if split == "cal" else 24):
                    raise ValueError("Unexpected number of documents")
                return np.array([[rv[s, domain, split, d, step][field] for d in docs] for s in SEEDS])

            def compare(a, b):
                nonlocal global_max_error
                err = np.max(np.abs(np.asarray(a) - np.asarray(b)))
                global_max_error = max(global_max_error, float(err))
                if err > 2e-10:
                    raise ValueError(f"Numerical discrepancy {arm}, {domain}, {err}")

            slopes = {}
            for metric in ("raw", "draw", "mixture"):
                diff = stack("valid", metric, 32) - stack("valid", metric, 0)
                check = cat["change_0_32"][metric]
                compare(diff.mean(), check["mean"])
                compare(diff.mean(axis=1), check["by_seed"])
                compare(bootstrap(diff), check["joint95"])
                compare([stack("valid", metric, step).mean() for step in STEPS], cat["valid_mean"][metric])
                slopes[metric] = check["mean"]
            natives = {}
            for step in (0, 32, 128):
                delta = stack("valid", "native_bf16", step) - stack("valid", "raw", step)
                check = cat["native_bf16_minus_raw"][str(step)]
                compare(delta.mean(), check["mean"])
                compare(bootstrap(delta), check["joint95"])
                natives[str(step)] = check["mean"]
            temp_hit = []
            for metric in ("draw", "mixture"):
                temperatures = [k for k in next(iter(rv.values())) if k.startswith("T")]
                errors = []
                for t in temperatures:
                    cost = 0.
                    for step in STEPS:
                        err = stack("cal", t, step).mean(axis=1) - stack("cal", metric, step).mean(axis=1)
                        cost += np.dot(err, err)
                    errors.append(cost)
                best = temperatures[int(np.argmin(errors))]
                curve = stack("valid", best, 32) - stack("valid", best, 0)
                answer = cat["calibrated_temperature"][metric]
                compare(float(best[1:]), answer["temperature"])
                compare(curve.mean(), answer["change"]["mean"])
                residual = slopes[metric] - curve.mean()
                compare(residual, answer["residual_change"]["mean"])
                temp_hit.append(bool(np.sign(curve.mean()) == np.sign(slopes[metric]) and abs(residual) <= .02))
            print(f"{arm:18s} {domain:13s} raw {slopes['raw']:+.5f} draw {slopes['draw']:+.5f} "
                  f"mixture {slopes['mixture']:+.5f} native32 {natives['32']:+.7f}")
            flags[arm][domain] = {"slopes": slopes, "native": natives, "temperature_explains_both": all(temp_hit)}
    print("Verified 42 arms, 27,216 document-checkpoint records and all reported primary changes.")
    print(f"Largest numeric discrepancy {global_max_error:.3g}.")
    return flags


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    run(parser.parse_args().results)
