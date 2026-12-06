"""Independent document-sum and bootstrap-multiplicity audit for the OPT decision table."""
import argparse
import csv
import gzip
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def read_documents(path):
    rows=defaultdict(dict)
    with gzip.open(path,"rt",encoding="utf8",newline="") as f:
        for r in csv.DictReader(f):
            rows[(r["doc"],r["operation"])][int(r["position"])]=r
    docs=sorted({d for d,_ in rows})
    ops=sorted({op for _,op in rows})
    def column(op,key):
        return np.array([math.fsum(float(r[key]) for r in rows[d,op].values())/len(rows[d,op]) for d in docs])
    return docs,ops,column


def weights(n):
    rng=np.random.default_rng(20261206)
    return np.stack([np.bincount(rng.integers(n,size=n),minlength=n)/n for _ in range(4000)])


def check(root, panel="transfer"):
    forecast_dir=root/"forecasts"/panel
    result_dir=root/"results"/panel
    forecast=json.loads((forecast_dir/"predictions.json").read_text(encoding="utf8"))["predictions"]
    result=json.loads((result_dir/"summary.json").read_text(encoding="utf8"))
    c,ops,cal=read_documents(forecast_dir/"calibration.csv.gz")
    t,ops2,test=read_documents(result_dir/"heldout.csv.gz")
    if len(c)!=64 or len(t)!=128 or ops!=ops2 or len(ops)!=9 or set(c)&set(t):
        raise ValueError("Panels disagree")
    wc,wt=weights(64),weights(128)
    errors=[]
    def compare(a,b):
        errors.append(float(np.max(np.abs(np.asarray(a)-np.asarray(b)))))
    protected,wrong,wrong_confident=0,0,0
    ordinary_decisive,stress_decisive=0,0
    for op in ops:
        forecast_row=forecast["operations"][op]
        row=result["operations"][op]
        for name in ("kl","hard","spacing","variance"):
            compare(cal(op,name).mean(),forecast_row["points"][name])
        lo=np.quantile(wc@cal(op,"lower"),.025)
        hi=np.quantile(wc@cal(op,"upper"),.975)
        call="under" if hi<.002 else ("over" if lo>.002 else "abstain")
        if call!=forecast_row["guarded_call"] or call!=row["guarded_call"]:
            raise ValueError("Guarded call disagrees")
        compare([lo,hi],forecast_row["guarded"])
        excess=test(op,"hard")
        bounds=np.quantile(wt@excess,[.025,.975])
        compare(bounds,row["hard_interval"])
        compare(excess.mean(),row["hard"])
        if call!="abstain":
            protected+=1
            if op.endswith(("center","natural")):
                ordinary_decisive+=1
            else:
                stress_decisive+=1
            wrong+=int((call=="under")!=(excess.mean()<.002))
            wrong_confident+=int((call=="under" and bounds[0]>.002) or (call=="over" and bounds[1]<.002))
    pair_record={(p["first"],p["second"]):p for p in result["pairs"]}
    for a,b in itertools.combinations(ops,2):
        if (a,b) not in pair_record:
            a,b=b,a
        diff=test(a,"hard")-test(b,"hard")
        compare(diff.mean(),pair_record[a,b]["difference"])
        compare(np.quantile(wt@diff,[.025,.975]),pair_record[a,b]["interval"])
    gate=protected>=5 and min(ordinary_decisive,stress_decisive)>0 and wrong==0 and wrong_confident==0
    if gate!=result["registered_budget_gate"] or max(errors)>1e-11:
        raise ValueError("Registered budget gate or numerical table disagrees")
    print(f"Verified {len(errors)} scalar/vector comparisons and the budget gate; maximum discrepancy {max(errors):.3g}.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=ROOT)
    ap.add_argument("--panel",choices=("transfer","transfer-1b"),default="transfer")
    args=ap.parse_args()
    check(args.root,args.panel)
