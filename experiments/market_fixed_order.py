"""Retrospective replay controls with an order frozen before the first case is opened."""
import argparse
import json
from pathlib import Path

import numpy as np

from market_certificates import case_costs, GRID


def compare(root):
    primary=json.loads((root/"decision.json").read_bytes())
    names=sorted(primary["candidates"])
    cases=sorted(primary["case_names"])
    points=primary["subgroups"]["panel"]["mean_scores"]
    ranking=sorted(names,key=lambda n:(points[n]["uniform512"],n))
    guess,rival=map(names.index,ranking[:2])
    unopened=case_costs(root/"contrasts.csv",cases,names)
    widths=unopened+unopened.transpose(0,2,1)
    others=[i for i,n in enumerate(names) if i!=guess]
    priority={
        "initial_runner_up":widths[:,guess,rival],
        "widest_rival":widths[:,guess,others].max(axis=1),
        "total_width":widths[:,guess,others].sum(axis=1),
    }
    # All three orders are frozen using only the packet, candidates, and point-reader scores.
    orders={m:sorted(range(len(cases)),key=lambda i:(-int(w[i]),cases[i])) for m,w in priority.items()}
    opened=np.minimum(unopened,case_costs(root/"opened-bounds.csv",cases,names))
    denominator=len(cases)*8*GRID
    result={}
    for method,order in orders.items():
        maximum=unopened.sum(axis=0)
        first=None
        bounds=[]
        for k in range(len(cases)+1):
            ticks=int(maximum.max(axis=1).min())
            bounds.append(ticks)
            if first is None and ticks*10_000<=denominator:
                first=k
            if k<len(cases):
                i=order[k]
                maximum+=opened[i]-unopened[i]
        result[method]=dict(first_certificate=first,case_order=[cases[i] for i in order],upper_regret_ticks=bounds)
    return dict(candidate_order=ranking,aggregate_denominator=denominator,methods=result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("results/market"))
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    target=a.out or a.root/"fixed-orders.json"
    target.write_bytes((json.dumps(compare(a.root),indent=2)+"\n").encode())
