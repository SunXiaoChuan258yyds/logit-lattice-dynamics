"""Independent sensitivity to pooling the fixed-256 FP16 writer's IID residual IDs.

Read the released row masses and conditional variances. This counterfactual
requires a two-pass writer, uses the same total bytes and evaluates no new RNG
seeds. Counts depend only on the teacher. No experiment modules are imported.
"""
import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def check(panel):
    folder = ROOT / "results" / ("adaptive-head-" + panel)
    with (folder / "rows.csv").open(newline="", encoding="utf8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["method"] == "fixed16"]
    with np.load(folder / "row-variances.npz") as archive:
        variances = archive["fixed16"]
    mass = np.array([float(row["T"]) for row in rows])
    old_count = np.array([int(row["N"]) for row in rows])
    positions = len(rows)
    assert list(range(positions)) == [int(row["row"]) for row in rows]
    assert all(int(row["k"]) == 256 for row in rows)
    assert variances.shape[0] == positions and mass.sum() > 0
    id_bytes = 4 if panel == "qwen" else 2
    head_bytes = positions * 256 * (id_bytes + 2)
    cap = 3076 * positions
    offsets = (positions + 1) * 4
    total_ids = (cap - offsets - head_bytes) // id_bytes
    assert total_ids >= positions
    ideal = 1 + (total_ids - positions) * mass / mass.sum()
    new_count = np.floor(ideal).astype(int)
    extra = int(total_ids - new_count.sum())
    assert 0 <= extra < positions
    order = np.argsort(-(ideal - new_count), kind="stable")
    new_count[order[:extra]] += 1
    charged = offsets + head_bytes + int(new_count.sum()) * id_bytes
    assert int(new_count.min()) >= 1 and charged <= cap < charged + id_bytes
    assert cap < 2**32 and np.all(old_count > 0)
    # The variance of an independent sample mean with n draws scales as 1/n.
    scaled = variances * (old_count / new_count)[:, None]
    old_rms = 1e6 * np.sqrt(variances.sum(axis=0).mean()) / positions
    new_rms = 1e6 * np.sqrt(scaled.sum(axis=0).mean()) / positions
    print(f"{panel:7s}  rows={positions}  allocated IDs={new_count.min()}..{new_count.max()}  "
          f"charged={charged}/{cap}  conditional RMS={old_rms:.4f} -> {new_rms:.4f} micro-nat")


if __name__ == "__main__":
    for name in ("qwen", "lfm", "lfm-cpu"):
        check(name)
