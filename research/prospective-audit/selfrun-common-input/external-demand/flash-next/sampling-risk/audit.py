"""Finite-population sampling audit of two immutable public position-KL reports."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / ".git").exists())
REV = "5294aa9ab94b0956742fc4c6528c21c1c3c08e42"
FILES = {
    "turboderp": ("kl-wiki2-td.json", "690a9f036f870d1ef949f7395e315ddacf0766dab4f1deaf5adff5e385ebc306"),
    "XeStrata": ("kl-wiki2-xe.json", "c8d39298520e69ea146dfe1bc077d4284eaad8cc35baa8ef9efc1085e74b5b73"),
}
KS = (4, 16, 64, 256)
DRAWS = 100000
SEED = 20261208
BATCH = 512


def scores(path):
    values = {}
    for name, (filename, expected_sha) in FILES.items():
        raw = (path / filename).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha:
            raise ValueError(f"Unexpected {filename} content")
        report = json.loads(raw)
        cases = {row["id"]: row for row in report["cases"]}
        assert len(cases) == len(report["cases"]) == 10 and report["valid_vocab_size"] == 248077
        documents = []
        for d in range(10):
            r = cases[f"wiki2_r{d}"]
            assert r["positions"] == list(range(2048)) and len(r["position_kld"]) == 2048
            documents.append(r["position_kld"])
        values[name] = np.asarray(documents, dtype=np.float64)
    return values


def stratified_draws(delta):
    """Partial Fisher-Yates in each stratum; share a permutation's prefixes among k."""
    docs, size = delta.shape
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = np.zeros((len(KS), DRAWS))
    columns = np.arange(size, dtype=np.int16)
    for doc in delta:
        for start in range(0, DRAWS, BATCH):
            stop = min(DRAWS, start + BATCH)
            n = stop - start
            remaining = np.broadcast_to(columns, (n, size)).copy()
            idx = np.arange(n)
            js = rng.integers(np.arange(max(KS))[:, None], size, size=(max(KS), n), dtype=np.int32)
            cumulative = np.zeros(n)
            ik = 0
            for t, j in enumerate(js):
                chosen = remaining[idx, j]
                cumulative += doc[chosen]
                remaining[idx, j] = remaining[:, t]
                if t + 1 == KS[ik]:
                    draws[ik,start:stop] += cumulative / (docs * KS[ik])
                    ik += 1
    return draws


def mc_interval(n, count):
    z = 1.959963984540054
    p = count / n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return [center-half, center+half]


def run(path):
    values = scores(path)
    delta = values["turboderp"] - values["XeStrata"]
    h, n = delta.shape
    mu = fmean(map(float, delta.ravel()))
    assert mu < 0
    variances = [math.fsum((float(x) - fmean_doc)**2 for x in row)/(n-1)
                 for row, fmean_doc in zip(delta, map(fmean, delta))]
    draws = stratified_draws(delta)
    summaries = []
    for k, sim in zip(KS, draws):
        design_var = math.fsum(variances) * (1-k/n)/(h*h*k)
        reversals = int((sim > 0).sum())
        ties = int((sim == 0).sum())
        p = reversals / DRAWS
        summaries.append({"per_doc": k, "total_positions": h*k, "variance": design_var, "se": math.sqrt(design_var),
                          "cantelli_upper": design_var/(design_var+mu*mu), "reversed": reversals, "ties": ties,
                          "p_reverse_mc": p, "mc_se_probability": math.sqrt(p*(1-p)/DRAWS),
                          "mc_wilson95": mc_interval(DRAWS, reversals), "sampled_mean": float(sim.mean()),
                          "sampled_variance": float(sim.var(ddof=1))})
    result = {"revision": REV, "report_sha256": {name: ref[1] for name,ref in FILES.items()},
              "design": "independent SRSWOR within each of 10 fixed WikiText windows with a shared index for both candidates",
              "sign": "KL(turboderp) - KL(XeStrata)", "finite_population_mean": mu,
              "candidate_means": {key: fmean(map(float,v.ravel())) for key,v in values.items()},
              "window_means": list(map(fmean,delta)), "window_variances_ddof_1": variances,
              "rng": "PCG64", "seed": SEED, "replicates": DRAWS, "batch": BATCH, "numpy": np.__version__,
              "sampling": "partial Fisher-Yates, independent replicates, nested prefixes for the four k values",
              "designs": summaries}
    (HERE / "design.json").write_bytes((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    for r in summaries:
        print(r["per_doc"], r["variance"], r["se"], r["p_reverse_mc"], r["mc_se_probability"], r["cantelli_upper"], r["mc_wilson95"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=REPO.parent/"flash-next-raw"/"results")
    run(parser.parse_args().reports)
