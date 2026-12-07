"""Exact two-message protocol for the ten public Qwen binary queries.

The buyer sends a bucket index, then the informed teacher sends a fixed-length
answer for that bucket. The per-bucket counts are exact physical obstructions.
"""
from functools import lru_cache
from itertools import combinations, permutations
from pathlib import Path
import json
import math

HERE=Path(__file__).resolve().parent
LIB=HERE.parent/"library-information"
NAMES=("artemis","importance","rom","static","unsloth")
EDGES=tuple(combinations(NAMES,2))
FULL=(1<<len(EDGES))-1


def code(order):
    return sum((order.index(a)<order.index(b))<<i for i,(a,b) in enumerate(EDGES))


def patterns(depth,record):
    if depth in (0,4,6):
        physical=4 if depth==0 else depth
        data=json.loads((LIB/f"qwen-prefix-{physical}-filled-orders.json").read_bytes())
        assert all(v["minimum_adjacent_gap_lower"]>2e-4 for v in data["orders"])
        rows=[code(v["order"]) for v in data["orders"]]
        if depth==0:assert len(set(rows))==math.factorial(len(NAMES))
        constraints=record["sufficient_messages"]["deterministic"]["strict_orders"] if depth else []
        feasible={code(p) for p in permutations(NAMES) if all(p.index(a)<p.index(b) for a,b in constraints)}
        assert set(rows)==feasible
        return rows
    # Independently established physical lower and upper for Rom/Static.
    active=record["sufficient_messages"]["deterministic"]["undecided_queries"]
    assert active==([["rom","static"]] if depth in (8,12) else [])
    return [0,1<<EDGES.index(("rom","static"))] if active else [0]


def optimize(rows):
    sizes=[len({p&g for p in rows}) for g in range(FULL+1)]

    def partition(cap):
        @lru_cache(None)
        def groups(mask):
            if sizes[mask]<=cap:return (mask,) if mask else ()
            # Break symmetry by putting the least edge in the first group.
            pivot=mask & -mask
            best=None;g=mask
            while g:
                if g&pivot and sizes[g]<=cap:
                    rest=groups(mask^g)
                    test=(g,)+rest
                    if best is None or len(test)<len(best):best=test
                g=(g-1)&mask
            return best if best is not None else (FULL,)*(len(EDGES)+1)
        return groups(FULL)

    out=[]
    for bits in range(5):
        for cap in sorted(set(sizes)):
            witnesses=partition(cap)
            if len(witnesses)<=2**bits and all(sizes[g]<=cap for g in witnesses):break
        assert sum(witnesses)==FULL and len({e for g in witnesses for e in range(10) if g>>e&1})==10
        out.append(dict(query_bits=bits,minimum_reply_messages=cap,reply_bits=(cap-1).bit_length(),
                        query_groups=[[list(EDGES[e]) for e in range(10) if mask>>e&1] for mask in witnesses]))
    return out


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser();cli.add_argument("--write",action="store_true");args=cli.parse_args()
    records={r["bits"]:r for r in json.loads((LIB/"qwen-catalogue.json").read_bytes())}
    out={str(d):optimize(patterns(d,records.get(d))) for d in (0,4,6,8,12,16)}
    p=HERE/"protocols.json"
    if args.write:p.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    else:assert out==json.loads(p.read_bytes())
    for d,r in out.items():print(d,[v["minimum_reply_messages"] for v in r],[v["reply_bits"] for v in r])
