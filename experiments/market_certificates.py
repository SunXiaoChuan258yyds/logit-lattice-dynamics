"""Upper regret bounds in integer arithmetic for every replay decision."""
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np

GRID=1<<40


def case_costs(path,cases,names):
    high=np.zeros((len(cases),len(names),len(names)),dtype=np.int64)
    seen=set()
    with path.open(encoding="utf8",newline="") as stream:
        for r in csv.DictReader(stream):
            i=cases.index(r["case"])
            a,b=names.index(r["a"]),names.index(r["b"])
            key=(i,min(a,b),max(a,b),int(r["stratum"]))
            if a==b or key in seen or key[-1] not in range(8):
                raise ValueError(f"Invalid or repeated record in {path}")
            seen.add(key)
            for j,k,value in ((a,b,float(r["upper"])),(b,a,-float(r["lower"]))):
                if not math.isfinite(value) or abs(value)>4096:
                    raise ArithmeticError("Excessive log-loss bound")
                high[i,j,k]+=math.ceil(value*GRID)
    if len(seen)!=len(cases)*8*len(names)*(len(names)-1)//2:
        raise ValueError("Incomplete bounds")
    return high


def strict(directory,cases,names,guess):
    hi=case_costs(directory/"contrasts.csv",cases,names)
    revealed=np.minimum(hi,case_costs(directory/"opened-bounds.csv",cases,names))
    lower=-hi.transpose(0,2,1)
    n=len(cases)
    denom=n*8*GRID
    threshold=denom//10000
    # At most 168 rows of magnitude 4096 are summed. All integer costs,
    # differences and partial sums are within the signed int64 range.
    costs=hi.sum(axis=0)
    chosen=[]
    first=None
    trajectory=[]
    candidate_index=names.index(guess)
    for step in range(n+1):
        maximum=costs.max(axis=1)
        if first is None and maximum.min()<=threshold:
            first=step
        author=maximum.argmin()
        trajectory.append(dict(reads=step,upper_regret=float(maximum[author]/denom),
                          candidate=names[author],upper_ticks=int(maximum[author]),
                          strict_best=any(all(costs[a,b]<0 for b in range(len(names)) if b!=a) for a in range(len(names))),
                          signs=int(sum(min(costs[a,b],costs[b,a])<0 for a,b in itertools.combinations(range(len(names)),2)))))
        if step<n:
            rival=max((b for b in range(len(names)) if b!=candidate_index),key=lambda b:costs[candidate_index,b])
            todo=[i for i in range(n) if i not in chosen]
            i=max(todo,key=lambda j:hi[j,candidate_index,rival]-lower[j,candidate_index,rival])
            chosen.append(i)
            costs+=revealed[i]-hi[i]
    if first is None:
        raise ValueError("No gamma certificate after all records")
    rng=np.random.default_rng(20261208)
    draws=[]
    for _ in range(1000):
        costs=hi.sum(axis=0)
        order=rng.permutation(n)
        for k in range(n+1):
            if np.min(costs.max(axis=1))<=threshold:
                draws.append(k)
                break
            if k==n:
                raise ValueError("Complete replay did not certify a winner")
            i=order[k]
            costs+=revealed[i]-hi[i]
    return dict(tick_unit="one over 2^40 per row",denominator=denom,threshold_ticks=threshold,
                greedy_certificate=first,greedy_order=[cases[i] for i in chosen],
                trajectory=trajectory,random_first=draws)
