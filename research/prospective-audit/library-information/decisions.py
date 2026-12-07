"""Rebuild the five fixed-catalogue bounds from rational witness and reader endpoints."""
import argparse
from fractions import Fraction as F
import itertools
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
NATIVE=HERE.parent/"native"
GAMMA=F(1,10000)


def read(path):
    return json.loads(path.read_bytes())


def bounds(width):
    arch=read(NATIVE/"orbits/evidence/qwen-stress.json")
    names=sorted(arch["inputs"]["candidate_npy"])
    outer={k:list(map(F,v[str(width)]["sealed_maximum_conditioned_outer"]))
           for k,v in arch["pair_stage_witnesses"].items()}
    if width==6:
        for k in ("artemis-unsloth","unsloth-rom"):
            receipt=read(HERE/("six-bit-"+k+".json"))
            assert receipt["inputs"]["prefix_sha256"]==arch["inputs"]["prefixes"]["6"]
            a,b=receipt["pair"]
            lo,hi=map(F,receipt["mean"])
            if a+"/"+b not in outer:
                a,b,lo,hi=b,a,-hi,-lo
            pair=a+"/"+b
            outer[pair]=[max(outer[pair][0],lo),min(outer[pair][1],hi)]
    if width==16:
        h=read(NATIVE/"fullword/normalizer/evidence/ucrt-header-reader.json")
        lim=next(iter(h["mean_signed_pair_bounds"].values()))
        outer["rom/static"]=[max(outer["rom/static"][0],F(lim[0])),min(outer["rom/static"][1],F(lim[1]))]
    upper={}
    for rand in (False,True):
        signs,active=[],[]
        for key,(lo,hi) in outer.items():
            a,b=key.split("/")
            if hi<0: signs.append((a,b))
            if lo>0: signs.append((b,a))
            if lo<0<hi and (lo*hi < -GAMMA*(hi-lo) if rand else min(-lo,hi)>GAMMA):
                active.append((a,b))
        patterns={tuple(order.index(a)<order.index(b) for a,b in active)
                  for order in itertools.permutations(names) if all(order.index(a)<order.index(b) for a,b in signs)}
        upper["random" if rand else "deterministic"]={
            "messages":len(patterns),"strict_orders":[list(s) for s in signs],
            "undecided_queries":[list(p) for p in active]}
    if width in (4,6):
        obj=read(HERE/f"qwen-prefix-{width}-filled-orders.json")
        assert obj["prefix_sha256"]==arch["inputs"]["prefixes"][str(width)]
        assert all(F(r["minimum_adjacent_gap_lower"])>2*GAMMA for r in obj["orders"])
        lower=len({tuple(r["order"]) for r in obj["orders"]})
        assert lower==len(obj["orders"])
    elif width in (8,12):
        if width==8:
            q=arch["pair_stage_witnesses"]["rom/static"]["8"]
            lo,hi=F(q["min"]["interval"][1]),F(q["max"]["interval"][0])
        else:
            q=read(NATIVE/"fullword/normalizer/evidence/prefix12-witness.json")
            lo,hi=F(q["witness_interval"][1]),F(q["source_interval"][0])
        assert lo<0<hi and (-lo)*hi>GAMMA*(hi-lo)
        lower=2
    else:
        lower=1
    for v in upper.values():
        assert v["messages"]>=lower
    return {"bits":width,"necessary_messages":lower,"sufficient_messages":upper}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    a=ap.parse_args()
    obj=[bounds(w) for w in (4,6,8,12,16)]
    path=HERE/"qwen-catalogue.json"
    if a.write: path.write_text(json.dumps(obj,indent=1)+"\n",encoding="utf-8")
    else: assert obj==read(path)
    for case in obj:
        lower=case["necessary_messages"]
        print(case["bits"],lower,[v["messages"] for v in case["sufficient_messages"].values()])


if __name__=="__main__":
    main()

