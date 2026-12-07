"""Compare additional released point readers with the same dense panel."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import numpy as np


def run(root, out):
    rows = []
    for family in ("pythia-160m","granite-4.0-350m"):
        report = json.loads((root/"results"/family/"report.json").read_bytes())
        for file in sorted((root/"secondary"/family).glob("*.json")):
            src = json.loads(file.read_bytes())
            for corpus, docs in src["per_doc_scores"].items():
                r = report["cells"][corpus]
                names = sorted(next(iter(docs.values())))
                point = {n:float(np.mean([v[n] for v in docs.values()])) for n in names}
                truth = r["true_mean_dense_kl"]
                win = min(point,key=lambda n:(point[n],n))
                diffs = []
                rev = 0
                material = 0
                for a,b in itertools.combinations(names,2):
                    true_gap = truth[a]-truth[b]
                    point_gap = point[a]-point[b]
                    diffs.append(abs(point_gap-true_gap))
                    if abs(true_gap) > .0001:
                        material += 1
                        rev += true_gap*point_gap < 0
                nrows = src["cell_rows"][corpus]
                total_rows = sum(src["cell_rows"].values())
                rows.append([family, corpus, src["method"], src["k"], nrows, src["row_stream_bytes"]*nrows//total_rows,
                             win, truth[win]-min(truth.values()), float(np.mean(diffs)), int(rev),material])
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["family","corpus","reader","k","rows","payload_bytes","winner","true_regret","pair_gap_mae","material_reversals","material_pairs"])
        w.writerows(rows)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    run(a.root,a.output)
