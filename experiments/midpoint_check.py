"""Evaluate a midpoint excess-loss bound on fixed two-point codebooks, in nats."""
import argparse
import csv
from pathlib import Path

import numpy as np

from phase_read import layout
from two_block_lower import MODELS


def pooling_bound(cost, key):
    """Bound the regret of any ordered path through positive KL increments."""
    n=len(cost)
    groups=[]
    for i,(c,k) in enumerate(zip(cost,key,strict=True)):
        start=i
        total=c
        gain=c*k
        while groups and groups[-1][2]/groups[-1][1] > gain/total:
            start, previous, increment = groups.pop()
            total+=previous
            gain+=increment
        groups.append((start,total,gain))
    start=np.array([g[0] for g in groups])
    count=np.diff(np.r_[start,n])
    slope=np.array([g[2]/g[1] for g in groups])
    expanded=np.repeat(slope,count)
    penalties=np.add.reduceat(cost*np.abs(key-expanded),start)/(2*slope)
    # Positive-width pool bounds need only be charged on their active ranges.
    wide=count>1
    if not np.any(wide):
        return 0.,0.
    a=np.minimum.reduceat(key,start)[wide]
    b=np.maximum.reduceat(key,start)[wide]
    h=penalties[wide]
    edges=np.r_[a,b]
    changes=np.r_[h,-h]
    sequence=np.argsort(edges,kind="stable")
    return float(h.sum()),float(np.cumsum(changes[sequence]).max())


def check(p, lo, hi):
    f = np.flatnonzero(hi > lo)
    if not len(f):
        return 0., 0., 0., 0.
    width = hi[f] - lo[f]
    mid = (hi[f]+lo[f]) / 2
    offset = np.log(np.sinh(width/2)/(width/2))
    order = np.argsort(mid, kind="stable")
    delta = offset.max()-offset.min()
    distance = np.nextafter(delta, np.inf)
    left = np.searchsorted(mid[order], mid[order]-distance, side="left")
    mass = np.r_[0., np.cumsum((p[f]*width)[order])]
    bound = np.expm1(delta/2)*np.max(mass[1:] - mass[left])
    inc = p[f]*np.exp(lo[f])*np.expm1(width)
    cost = p[f]*width
    base = np.dot(p,np.expm1(lo))
    mean = np.dot(p,lo)
    def best(indices):
        value = np.log1p(base + np.r_[0.,np.cumsum(inc[indices])]) - mean - np.r_[0.,np.cumsum(cost[indices])]
        return value.min()
    gap = best(order)-best(np.argsort(mid+offset,kind="stable"))
    if gap < -1e-11 or gap > bound+1e-11:
        raise ArithmeticError("Midpoint regret lies outside its theoretical bound")
    pooled, overlap = pooling_bound(cost[order], np.exp((mid+offset)[order]))
    if gap > overlap+1e-11 or overlap > pooled+1e-11:
        raise ArithmeticError("Invalid pooled regret bound")
    return float(gap), float(bound), pooled, overlap


def run(cache, out):
    rows=[]
    for model in MODELS:
        with np.load(cache/f"joint-{model}.npz",allow_pickle=False) as data:
            for z, article, position in zip(data["scores"], data["article_id"], data["position"], strict=True):
                p, _, lo, hi, _ = layout(z)
                gap,bound,pooled,overlap=check(p,lo,hi)
                rows.append(dict(model=model,article=str(article),position=int(position),
                                 gap_nat=gap,bound_nat=bound,pooled_nat=pooled,overlap_nat=overlap))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",encoding="utf8",newline="") as dest:
        writer=csv.DictWriter(dest,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for model in MODELS:
        values=[r for r in rows if r["model"]==model]
        print(model, np.mean([v["gap_nat"] for v in values]),np.mean([v["bound_nat"] for v in values]),
              np.max([v["bound_nat"] for v in values]),np.mean([v["pooled_nat"] for v in values]),np.mean([v["overlap_nat"] for v in values]))


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    run(args.cache,args.out)
