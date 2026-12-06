"""Rebuild the OPT head decisions and compare frozen forecasts with held-out targets."""
import argparse
import csv
import gzip
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ORDINARY = ("bf16_natural", "bf16_center", "fp16_natural", "fp16_center")
STRESS = ("bf16_plus128", "bf16_plus512", "bf16_minus512", "bf16_plus1024", "fp16_plus512")
OPS = ORDINARY + STRESS
FIELDS = ("kl", "lower", "upper", "spacing", "variance", "hard", "ref_ce", "gauge")
POINT = ("kl", "spacing", "variance", "hard", "zero")
BUDGET = .002


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")


def panel(path, size):
    grouped = {}
    with gzip.open(path, "rt", newline="", encoding="utf8") as f:
        for row in csv.DictReader(f):
            key = (row["doc"],row["operation"])
            index = int(row["position"])
            group = grouped.setdefault(key,{})
            if index in group or row["operation"] not in OPS:
                raise ValueError("Invalid operation or repeated position")
            group[index] = [float(row[k]) for k in FIELDS]
    docs = sorted({doc for doc, _ in grouped})
    if len(docs)!=size:
        raise ValueError("Unexpected panel size")
    values, max_gauge, ntokens = [], np.zeros(len(OPS)), 0
    for doc in docs:
        positions = sorted(grouped[doc,OPS[0]])
        if not positions or not set(positions)<=set(range(8,129,8)):
            raise ValueError("Invalid target position")
        ntokens += len(positions)
        obs = []
        for i, op in enumerate(OPS):
            by_position = grouped[doc,op]
            if sorted(by_position)!=positions:
                raise ValueError("Unpaired observations")
            rows = np.array([by_position[x] for x in positions])
            max_gauge[i] = max(max_gauge[i],np.abs(rows[:,-1]).max())
            obs.append(rows.mean(0))
        values.append(obs)
    data=np.array(values)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite readout")
    return {name:data[:,:,i] for i,name in enumerate(FIELDS)},docs,ntokens,max_gauge


def resamples(n):
    return np.random.default_rng(20261206).integers(0,n,size=(4000,n))


def intervals(values, draws):
    return np.quantile(values[draws].mean(1),[.025,.975],axis=0)


def decision(lo, hi):
    if hi<BUDGET:
        return "under"
    if lo>BUDGET:
        return "over"
    return "abstain"


def predict(path):
    a,docs,n,max_gauge = panel(path,64)
    draws=resamples(len(docs))
    upper=intervals(a["upper"],draws)[1]
    lower=intervals(a["lower"],draws)[0]
    ordinary=intervals(a["kl"],draws)
    forecast={}
    for j,op in enumerate(OPS):
        points={k:float(a[k][:,j].mean()) for k in POINT if k!="zero"}
        points["zero"]=0.
        forecast[op] = dict(points=points,guarded=[lower[j],upper[j]],
                            guarded_call=decision(lower[j],upper[j]),kl_interval=ordinary[:,j].tolist(),
                            kl_call=decision(*ordinary[:,j]),max_fp32_gauge_error=max_gauge[j])
    orders={method:sorted(OPS,key=lambda k:(forecast[k]["points"][method],k)) for method in POINT}
    return dict(documents=len(docs),targets=n,budget=BUDGET,operations=forecast,rank_low_to_high=orders)


def evaluate(fit, path):
    a,docs,n,max_gauge=panel(path,128)
    draws=resamples(len(docs))
    val=a["hard"].mean(0)
    ranges=intervals(a["hard"],draws)
    operations={}
    for j,op in enumerate(OPS):
        p=fit["operations"][op]
        call=p["guarded_call"]
        observed=decision(val[j],val[j])
        resolved=decision(*ranges[:,j])
        operations[op]=dict(hard=val[j],hard_interval=ranges[:,j].tolist(),observed_side=observed,
                            interval_side=resolved,test_kl=float(a["kl"][:,j].mean()),
                            test_minus_cal_kl=float(a["kl"][:,j].mean()-p["points"]["kl"]),
                            reference_ce=float(a["ref_ce"][:,j].mean()),max_fp32_gauge_error=max_gauge[j],
                            guarded_call=call,kl_call=p["kl_call"],wrong_side=call!="abstain" and call!=observed,
                            confident_reversal=call!="abstain" and resolved not in (call,"abstain"),
                            errors={k:abs(p["points"][k]-val[j]) for k in POINT})
    pairs=[]
    for i,j in itertools.combinations(range(len(OPS)),2):
        x,y=OPS[i],OPS[j]
        difference=a["hard"][:,i]-a["hard"][:,j]
        lo,hi=intervals(difference,draws)
        actual=float(difference.mean())
        orders={}
        for method in POINT:
            ranking=fit["rank_low_to_high"][method]
            forecast_sign=np.sign(ranking.index(x)-ranking.index(y))
            orders[method]=bool(forecast_sign==np.sign(actual))
        pairs.append(dict(first=x,second=y,difference=actual,interval=[lo,hi],correct=orders,
                          kl_credible_reversal=not orders["kl"] and (bool(lo>0) or bool(hi<0))))
    groups={}
    for name,group in (("ordinary",ORDINARY),("stress",STRESS),("all",OPS)):
        entries=[operations[k] for k in group]
        pairset=[p for p in pairs if p["first"] in group and p["second"] in group]
        mae={k:float(np.mean([e["errors"][k] for e in entries])) for k in POINT}
        counts=dict(decisive=sum(e["guarded_call"]!="abstain" for e in entries),
                    wrong_side=sum(e["wrong_side"] for e in entries),
                    confident_reversals=sum(e["confident_reversal"] for e in entries))
        groups[name]=dict(**counts,mae=mae,pairs=len(pairset),
                          correctly_ordered={k:sum(p["correct"][k] for p in pairset) for k in POINT},
                          better_than_three=all(mae["kl"]<mae[k] for k in ("spacing","variance","hard")))
    g=groups["all"]
    success=(g["decisive"]>=5 and groups["ordinary"]["decisive"]>=1 and groups["stress"]["decisive"]>=1
             and g["wrong_side"]==0 and g["confident_reversals"]==0)
    return dict(documents=len(docs),targets=n,operations=operations,pairs=pairs,groups=groups,
                registered_budget_gate=success,registered_point_gate=g["better_than_three"] and groups["ordinary"]["better_than_three"])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cal",type=Path,default=ROOT/"forecasts/transfer/calibration.csv.gz")
    ap.add_argument("--fit",type=Path,default=ROOT/"forecasts/transfer/predictions.json")
    ap.add_argument("--observed",type=Path,default=ROOT/"results/transfer/heldout.csv.gz")
    ap.add_argument("--output",type=Path,default=ROOT/"reproduced/transfer-summary.json")
    args=ap.parse_args()
    frozen=json.loads(args.fit.read_text(encoding="utf8"))
    rebuilt=predict(args.cal)
    if rebuilt!=frozen["predictions"]:
        raise ValueError("Calibration replay differs from frozen predictions")
    dump(args.output,evaluate(rebuilt,args.observed))


if __name__=="__main__":
    main()
