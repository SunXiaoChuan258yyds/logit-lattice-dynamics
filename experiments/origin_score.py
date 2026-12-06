"""Aggregate the sealed two-checkpoint deployable-head comparison on CPU."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("pythia70","distilgpt2")
METHODS = ("natural","mean","alpha","bias","learned","natural_unpadded","oracle_mu","oracle_max")
BASELINES = ("mean","alpha","bias")


def compute(data):
    resamples = np.random.default_rng(271828).integers(0,128,(4000,128))
    def interval(x):
        d=x.mean(axis=1)
        low,high=np.percentile(d[resamples].mean(axis=1),[2.5,97.5])
        return dict(mean=float(d.mean()),low=float(low),high=float(high))
    result={}
    first_docs = None
    for name in MODELS:
        with gzip.open(data/(name+".csv.gz"),"rt",encoding="utf8",newline="") as f:
            rows=list(csv.DictReader(f))
        docs=sorted({r["doc"] for r in rows})
        if first_docs is not None and first_docs != docs:
            raise ValueError("Checkpoints were scored on different test documents")
        first_docs = docs
        if len(docs)!=128 or len(rows)!=len(METHODS)*128*16:
            raise ValueError("Document/position panel is incomplete")
        tables,values={},{}
        for method in METHODS:
            block=sorted((r for r in rows if r["method"]==method),key=lambda r:(r["doc"],int(r["position"])))
            if [(r["doc"],int(r["position"])) for r in block]!=[(d,i) for d in docs for i in range(8,129,8)]:
                raise ValueError("Position alignment failed")
            v={metric: np.array([float(r[metric]) for r in block]).reshape(128,16)
               for metric in ("ce","reference_ce","origin_squared_error","kl","fp_gauge_delta")}
            values[method]=v
            tables[method]=dict(ce=interval(v["ce"]),excess=interval(v["ce"]-v["reference_ce"]),kl=interval(v["kl"]),
                                origin_rms=float(np.sqrt(v["origin_squared_error"].mean())),
                                gauge_max_abs=float(abs(v["fp_gauge_delta"]).max()))
        gains={m:interval(values[m]["ce"]-values["learned"]["ce"]) for m in METHODS if m!="learned"}
        passed={k:(gains[k]["mean"]>=.002 and gains[k]["low"]>0) for k in BASELINES}
        result[name]=dict(methods=tables,baseline_minus_learned=gains,primary_comparisons=passed,
                          incremental_claim_supported=all(passed.values()), reference_ce=float(values["natural"]["reference_ce"].mean()),
                          all_gauge_checks_within_tolerance=all(item["gauge_max_abs"]<=.002 for item in tables.values()))
    return dict(models=result,cross_family_incremental_claim_supported=all(v["incremental_claim_supported"] for v in result.values()),
                documents=128,positions_per_document=16,bootstrap_seed=271828,replicates=4000)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input",type=Path,default=ROOT/"results/origin")
    ap.add_argument("--output",type=Path)
    a=ap.parse_args()
    out=a.output or a.input/"summary.json"
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(compute(a.input),sort_keys=True,indent=2)+"\n",encoding="utf8")

