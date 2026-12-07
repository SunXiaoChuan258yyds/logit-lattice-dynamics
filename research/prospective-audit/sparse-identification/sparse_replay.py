"""Reconstruct regret lower bounds from saved, physically re-encoded teacher witnesses."""
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
GAMMA=.0001

def summarize(cases):
    output={}
    for name,case in cases.items():
        rows=case["rows"]
        assert len(rows)==48 and len({r["id"] for r in rows})==48
        n=len(case["names"])
        pairs=list(itertools.permutations(range(n),2))
        gaps=[]
        for j,pair in enumerate(pairs):
            one=[r["worlds"][j] for r in rows]
            assert all(tuple(x["pair"])==pair and x["shift"] in (-1,0,1,2,4,8,16) for x in one)
            # Lower-bound each file's mean regret by comparing it against the best provable rival on the same full panel.
            lo=[math.nextafter(math.fsum(x["costs"][a][0] for x in one)/48,-math.inf) for a in range(n)]
            hi=[math.nextafter(math.fsum(x["costs"][a][1] for x in one)/48,math.inf) for a in range(n)]
            gaps.append([max(0.,math.nextafter(l-min(hi),-math.inf)) for l in lo])
        deterministic=min(max(world[a] for world in gaps) for a in range(n))
        # Search explicitly for a distribution on <=3 worlds. One such prior lower-bounds every lottery's worst regret.
        best,pick=0.,None
        for inds in itertools.combinations(range(len(gaps)),3):
            for i in range(33):
                for j in range(33-i):
                    weights=(i,j,32-i-j)
                    val=min(math.fsum(w*gaps[k][a] for w,k in zip(weights,inds))/32 for a in range(n))
                    val=math.nextafter(val,-math.inf)
                    if val>best:
                        best,pick=val,dict(indices=inds,weights32=weights)
        output[name]=dict(deterministic_lower=deterministic,lottery_lower=best,
                          lottery_prior=pick, per_world_regret_lower=gaps, changed_rows=[
                              sum(r["worlds"][i]["shift"]!=-1 for r in rows) for i in range(6)])
    return output

if __name__=="__main__":
    data=json.loads((HERE/"witnesses.json").read_bytes())
    computed=summarize(data["cases"])
    assert json.loads(json.dumps(computed))==data["summary"]
    for k,v in computed.items():print(k,v["deterministic_lower"],v["lottery_lower"],v["changed_rows"])
