"""Check fixed-mass box widths against grid extrema and the original exact-head reader."""
from itertools import product, combinations
from pathlib import Path
import math
import random

import numpy as np
from mixed_record import r
from qeval_bounds import ideal, prepare_pair

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[4].parent/"selfrun-common-input"


def direction(c, b, d):
    a = sum(c)
    ordered = sorted(zip(d, c), reverse=True)
    prefix = width = 0
    for (value, cap), (nxt, _) in zip(ordered, ordered[1:]):
        prefix += cap
        width += (value-nxt)*min(prefix, a-prefix, b, a-b)
    return width


def check_integer():
    rng = random.Random(18931)
    tests = [
        ((1,1,1), 1.5, (2,1,0)),  # scale by two to keep this odd-vocabulary tie case integral
        ((1,1,4), 3, (2,0,1)), ((2,0,1), 0, (3,-1,9)),
        ((2,0,1), 3, (3,-1,9)), ((0,0), 0, (2,1)),
    ]
    for i in range(64):
        c=tuple(rng.randrange(4) for _ in range(2+i%4))
        tests.append((c,rng.randrange(sum(c)+1),tuple(rng.randrange(-3,4) for _ in c)))
    for c,b,d in tests:
        if b != int(b):
            c, b = tuple(2*x for x in c), int(2*b)
        a=sum(c)
        pts=[p for p in product(*(range(x+1) for x in c)) if sum(p)==b]
        values=[sum(x*y for x,y in zip(p,d)) for p in pts]
        assert max(values)-min(values) == direction(c,b,d)
        two_tv=max(sum(abs(x-y) for x,y in zip(p,q)) for p in pts for q in pts)
        subsets=[sum(c[i] for i in I) for k in range(len(c)+1) for I in combinations(range(len(c)),k)]
        assert two_tv == 2*max(min(t,a-t,b,a-b) for t in subsets)
    print(f"{len(tests)} exact integer box/direction and TV checks")


def verify_row(family):
    folder=WORK/"natural/panel1"/family
    rows=r.read(folder/"rows.json")
    assert rows["rows"][0]["doc"]=="doc01"
    records=HERE.parents[1]/"natural/records/panel1"
    sealed=r.read(records/(family+"-forecast.json"))
    packets=r.read(records/(family+"-packets.json"))
    assert r.digest(folder/"rows.json")==sealed["rows_sha256"]==packets["rows_sha256"]
    for name in ("teacher","early","late"):
        digest=packets["teacher_sha256"] if name=="teacher" else sealed["candidate_sha256"][name]
        assert r.digest(folder/(name+".npy"))==digest
    z,a,b=(np.load(folder/(name+".npy"),mmap_mode="r")[0] for name in ("teacher","early","late"))
    weights=np.exp(z.astype(float)-float(z.max()))
    prob=weights/math.fsum(weights)
    contrast=prepare_pair(a,b)
    chosen=np.argsort(-z,kind="stable")
    # Matched mixed head and original high-ceiling qeval head.
    for k in (len(z)//24,r.topk_width(len(z),8)):
        hidden=chosen[k:]; cap=prob[chosen[k-1]]
        n=len(hidden); total=n*cap; tail=math.fsum(prob[hidden])
        d=np.sort(contrast.d[hidden])[::-1]
        j=np.arange(1,n)
        widths=np.minimum(np.minimum(j*cap,(n-j)*cap), min(tail,total-tail))
        direct=math.fsum((d[:-1]-d[1:])*widths)
        fill=math.floor(tail/cap); rem=tail-fill*cap
        greedy=(math.fsum(d[:fill])-math.fsum(d[::-1][:fill]))*cap
        if fill<n:
            greedy+=rem*(d[fill]-d[::-1][fill])
        tv=min(tail,total-tail,(n//2)*cap)
        outer=ideal(z,k).pair(contrast)
        width=outer[1]-outer[0]
        assert abs(direct-greedy)<1e-13
        assert width>=direct-1e-13 and width-direct<1e-8
        print(f"{family} K={k} n={n} tail={tail:.12g} A={total:.12g} TV={tv:.12g} "
              f"width={direct:.12g} greedy_diff={abs(direct-greedy):.3g} oracle_excess={width-direct:.3g}")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Use normal Python assertion checking")
    check_integer()
    for f in ("smol135","qwen05"):
        verify_row(f)

