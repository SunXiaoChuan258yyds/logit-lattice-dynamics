"""Exact tiny finite-population calibration check, sensitivity and placebo-panel diagnostics."""
from itertools import combinations
import json
import math

import numpy as np

import study as e


def tiny():
    rng = np.random.default_rng(20261207)
    counts = 0
    checked = 0
    worst = 1.
    for n in range(3,10):
        for m in range(1,n+1):
            k=e.outliers(n,m)
            scores=np.arange(n)
            bad=0
            for ss in combinations(range(n),m):
                bad += np.sum(scores>max(scores[list(ss)])) > k
                counts+=1
            assert 10*bad <= math.comb(n,m)
            checked+=1
            worst=min(worst,1-bad/math.comb(n,m))
    simulations=0
    for _ in range(6):
        n=8
        lo = rng.integers(-30,0,(n,3))
        hi = rng.integers(1,30,(n,3))
        p = (lo+hi)/2.
        x = rng.uniform(lo,hi)
        t = 0.
        m=4
        frame=np.arange(n)
        k=e.outliers(n,m)
        cover=0
        for ss in combinations(range(n),m):
            draw=np.array(ss)
            mask=np.isin(frame,draw)
            schedule=np.concatenate([draw,frame[~mask]])
            a,b=e.extremes(lo,hi,x,p,frame,draw,mask,schedule,k,True)
            stop=e.first(e.trajectory(hi[schedule],x[schedule]),t)
            cover += e.first(a,t)<=stop<=e.first(b,t)
            simulations+=1
        assert 10*cover>=9*math.comb(n,m)
    return dict(rank_tables=checked,enumerated_rank_subsets=counts,minimum_coverage_distinct_scores=worst,enumerated_multi_rival_pilot_schedules=simulations)


def metrics(loader):
    lo,hi,x,p,t=loader()
    midpoint=(lo+hi)/2
    diff=hi-lo
    rng=np.random.default_rng(20261208)
    if loader is e.load_qwen:
        obj=json.loads((e.RESULT/"market"/"fixed-orders.json").read_bytes())
        public_order=obj["methods"]["initial_runner_up"]["case_order"]
    else:
        public_order=json.loads((e.RESULT/"market_cross_family"/"order.json").read_bytes())["static_order"]
    sorted_ids=np.argsort(public_order)
    vals={"truth":[], "midpoint":[], "packet":[]}
    for _ in range(1000):
        seq=sorted_ids[rng.permutation(len(lo))]
        for key,z in (("truth",x),("midpoint",midpoint),("packet",np.clip(p,lo,hi))):
            vals[key].append(e.first(e.trajectory(hi[seq],z[seq]),t))
    probs=[.025,.5,.975]
    random_orders={key:list(map(int,np.quantile(a,probs,method="inverted_cdf"))) for key,a in vals.items()}
    error={key:float(np.abs(np.array(a)-vals["truth"]).mean()) for key,a in vals.items() if key!="truth"}
    return dict(packet_midpoint_sensitivity=[{"eta":eta, "lower":e.first(e.trajectory(hi,midpoint-eta*diff),t), "upper":e.first(e.trajectory(hi,midpoint+eta*diff),t)} for eta in (0,.005,.01,.02,.05,.1)],observed_max_normalized_midpoint_error=float((np.abs(x-midpoint)/diff).max()),random_order_fixed_incumbent_025_50_975=random_orders,matched_random_order_mean_absolute_error=error)


if __name__=="__main__":
    evidence={"tiny":tiny(), "Qwen":metrics(e.load_qwen),"LFM":metrics(e.load_lfm)}
    (e.HERE/"checks.json").write_text(json.dumps(evidence,indent=2)+"\n",encoding="utf8")
    print(evidence)
