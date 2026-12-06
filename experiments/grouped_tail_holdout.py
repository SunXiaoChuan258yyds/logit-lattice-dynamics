"""Evaluate the locked same-payload grouped-event reader on 160 disjoint Qwen positions."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from paired_reference import normalized
from rank_consumer import cached_kld_rows, encode_teacher
from rank_public_transfer import ROOT, csv_out
from variable_rate_holdout import rows

LOCK="92726b9186e774ab96dcfc603873bf7f56456b58"


def row_scores(z, q):
    ids, loghead = encode_teacher(z, 512)
    h = np.exp(loghead.astype(np.float64))
    tail = max(-np.expm1(-1e-7), 1-h.sum())
    total = h.sum()+tail
    h,tail = h/total,tail/total
    lp = normalized(z)
    lq = normalized(q)
    p = np.exp(lp)
    keep = np.ones(len(z),bool)
    keep[ids] = False
    dense = (p*(lp-lq)).sum(axis=1)
    head = ((np.log(h)-lq[:,ids])*h).sum(axis=1)
    logtail = np.log(np.exp(lq[:,keep]).sum(axis=1))
    grouped = head + tail*(np.log(tail)-logtail)
    uniform = head + tail*(np.log(tail/keep.sum())-lq[:,keep].mean(axis=1))
    public = []
    for candidate in q:
        value = cached_kld_rows(ids,loghead,candidate,len(z))
        public.append(max(0.,float(value)))
    return dict(dense=dense,uniform=uniform,grouped=grouped,source=public)


def summary(records):
    output={}
    for scope in ["all",*("case"+str(i) for i in range(10))]:
        selected=records if scope=="all" else [r for r in records if int(r["case"])==int(scope[4:])]
        if len(selected)!=(160 if scope=="all" else 16): raise ValueError(scope)
        true=np.array([float(r["dense_A"])-float(r["dense_B"]) for r in selected])
        result={}
        for method in ("dense","uniform","grouped","source"):
            gap=np.array([float(r[method+"_A"])-float(r[method+"_B"]) for r in selected])
            error=gap-true
            result[method]=dict(gap=float(gap.mean()),mean_error=float(error.mean()),
                                absolute_panel_error=float(abs(error.mean())),row_rmse=float(np.sqrt(np.mean(error**2))),
                                winner="B" if gap.mean()>0 else ("A" if gap.mean()<0 else "tie"))
        output[scope]=result
    m=output["all"]
    return dict(protocol=LOCK,positions=160,windows=10,by_scope=output,
                forecast_passed=m["grouped"]["absolute_panel_error"]<=.75*m["uniform"]["absolute_panel_error"])


def run(cache, out):
    source=ROOT/"results/variable-rate-holdout-source"
    with (source/"dense.csv").open(encoding="utf8",newline="") as f:
        verified={(int(r["case"]),int(r["position"])):(float(r["A"]),float(r["B"])) for r in csv.DictReader(f)}
    out.mkdir(exist_ok=True,parents=True)
    data=[]
    for meta,z,q,_ in rows(cache):
        case,pos=meta["doc"],meta["position"]
        scores=row_scores(z,q)
        if not np.allclose(scores["dense"],verified[(case,pos)],atol=2e-13,rtol=0):
            raise ValueError("independent dense verification failed")
        r=dict(case=case,position=pos)
        for method,ab in scores.items():
            r[method+"_A"],r[method+"_B"]=map(float,ab)
        data.append(r)
    csv_out(out/"rows.csv",data)
    report=summary(data)
    (out/"summary.json").write_bytes((json.dumps(report,indent=2)+"\n").encode())
    print(json.dumps(report["by_scope"]["all"],indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,default=ROOT/"build/qwen-variable-holdout")
    ap.add_argument("--out",type=Path,default=ROOT/"results/grouped-tail-holdout")
    a=ap.parse_args()
    run(a.cache,a.out)
