"""Compute independent dense losses after a Git-locked forecast on the actual files."""
import argparse
from itertools import combinations
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "heldout-layout"))
from inputs import binding, read, save, sha
sys.path.insert(0, str(HERE.parents[3] / "experiments"))
from market_score import certified_softmax, opened_bounds
from paired_reference import normalized


def audit(lock, work):
    records = HERE / "records"
    forecast_path = records / "forecast.json"
    binding(forecast_path, lock)
    forecast = read(forecast_path)
    seal_path = records / "seal.json"
    binding(seal_path, forecast["packet_lock"])
    seal = read(seal_path)
    assert sha(seal_path) == forecast["seal_sha256"]
    captures = work / "captures"
    rows = read(captures / "rows.json")["rows"]
    assert len(rows) == 24 and sha(captures / "rows.json") == seal["rows_sha256"] == forecast["rows_sha256"]
    source = read(HERE / "acquisition/sources.json")
    expected = dict(forecast["candidates"], teacher=seal["teacher_sha256"])
    assert set(expected) == set(source["objects"])
    arrays = {}
    for name, digest in expected.items():
        path = captures / (name + ".npy")
        assert sha(path) == digest
        cap = read(captures / (name + "-capture.json"))
        assert cap["sha256"] == digest and cap["rows_sha256"] == seal["rows_sha256"]
        assert cap["model_sha256"] == source["objects"][name]["sha256"]
        mat = np.load(path, allow_pickle=False, mmap_mode="r")
        assert mat.shape == (24, 262144) and mat.dtype.str == "<f4" and np.isfinite(mat).all()
        arrays[name] = mat
    names = sorted(forecast["candidates"])
    result = []
    for i, row in enumerate(rows):
        assert row["row"] == i and row["doc"] == f"doc{i//2+1:02d}"
        teacher = arrays["teacher"][i]
        t_bounds = certified_softmax(teacher)
        logp = normalized(teacher.astype("float64"))
        prob = np.exp(logp)
        z = {a: arrays[a][i].astype("float64") for a in names}
        z_bounds = {a: certified_softmax(x)[2] for a,x in z.items()}
        kl = {a: float(np.dot(prob, logp-normalized(x))) for a,x in z.items()}
        contrasts = {}
        for a,b in combinations(names, 2):
            lo,hi = opened_bounds(t_bounds, z[a], z[b], z_bounds[a], z_bounds[b])
            assert lo <= kl[a]-kl[b] <= hi
            contrasts[a+"/"+b] = [lo,hi]
        result.append(dict(index=i, doc=row["doc"], position=row["position0"], kl=kl, contrasts=contrasts))
    out = dict(forecast_lock=lock, forecast_sha256=sha(forecast_path), source_sha256=sha(HERE/"acquisition/sources.json"),
               teacher_sha256=seal["teacher_sha256"], candidates=forecast["candidates"], rows=result)
    save(records/"dense.json", out)
    print(len(result), "dense rows,", len(result[0]["contrasts"]), "candidate pairs each.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", required=True)
    parser.add_argument("--work", type=Path, default=HERE.parents[3].parent / "selfrun-service-trial")
    args = parser.parse_args()
    audit(args.lock, args.work)
