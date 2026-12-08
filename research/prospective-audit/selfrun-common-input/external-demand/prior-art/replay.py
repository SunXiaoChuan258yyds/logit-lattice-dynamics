"""Recompute the challenge's published mean-KL category leaders from the November snapshot."""
from collections import Counter
from pathlib import Path
import json
import math
HERE=Path(__file__).resolve().parent
def load(name):return json.loads((HERE/name).read_bytes())
def build():
    j=load("november.json");src=j["entries"]; fuzz=.0025
    def score(x):return x["scores"]["kld_mean"]
    def dominates(a,b):
        return a["bytes"]<=b["bytes"]*(1+fuzz) and score(a)<=score(b) and (a["bytes"]<b["bytes"] or score(a)<score(b))
    best=[b for b in src if not any(dominates(a,b) for a in src if a is not b)]
    ud=sorted((q for q in src if q["group"]=="ud"),key=lambda q:q["bytes"])
    front=[]
    for x in ud:
        if not front or score(x)<score(front[-1]):front.append(x)
    def ratio(q):
        i=0
        while i<len(front)-2 and front[i+1]["bytes"]<q["bytes"]:i+=1
        a,b=front[i:i+2];t=(q["bytes"]-a["bytes"])/(b["bytes"]-a["bytes"])
        return score(q)/math.exp(math.log(score(a))+t*(math.log(score(b))-math.log(score(a))))
    def category(q):
        bpw=q["bytes"]*8/j["params"]
        return next((c["id"] for c in sorted(j["categories"],key=lambda c:c["min"]) if c["min"]<=bpw<=c["max"]),None)
    cases={}
    for c in j["categories"]:
        rows=[q for q in src if category(q)==c["id"]]
        eligible=[q for q in best if category(q)==c["id"]]
        winner=min(eligible,key=lambda q:(ratio(q),q["bytes"]),default=None)
        cases[c["id"]]=dict(entries=len(rows),pareto=len(eligible),winner=winner["name"] if winner else None,
                             normalized_error=ratio(winner) if winner else None,
                             largest_file=min(rows,key=lambda q:-q["bytes"])["name"] if rows else None,
                             best_raw_mean_KL=min(rows,key=score)["name"] if rows else None)
    return dict(total=len(src),references=sum(x.get("reference",False) for x in src),tier=dict(Counter(x["tier"] for x in src)),
                authors=dict(Counter(x["author"] for x in src)),categories=cases,frontier=len(best),ud_frontier=len(front))
if __name__=="__main__":
    value=(json.dumps(build(),indent=2,sort_keys=True)+"\n").encode()
    p=HERE/"leaders.json"
    if p.exists():assert p.read_bytes()==value
    else:p.write_bytes(value)
