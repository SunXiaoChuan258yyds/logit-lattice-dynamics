"""Independent exact polytope vertex checks and optional real-writer synthetic checks."""
import argparse
from fractions import Fraction as F
from itertools import product

import numpy as np

from qeval_bounds import Row, ideal, physical, prepare_pair, r


def vertices(lo,hi,a,b):
    # Interior-mass vertices are corners. A cut at a or b adds at most one free coordinate.
    n = len(lo)
    for x in product(*zip(lo,hi)):
        if a<=sum(x)<=b:
            yield x
    for i in range(n):
        choices = [(lo[j],hi[j]) if j!=i else (F(0),) for j in range(n)]
        for x in product(*choices):
            for mass in (a,b):
                value = mass-sum(x)
                if lo[i]<=value<=hi[i]:
                    yield x[:i]+(value,)+x[i+1:]


def exact_boxes():
    rng = np.random.default_rng(27211)
    for case in range(24):
        n = 5
        lo = [F(int(x),16) for x in rng.integers(0,5,n)]
        hi = [x+F(int(y),16) for x,y in zip(lo,rng.integers(1,6,n))]
        span = sum(hi)-sum(lo)
        a,b = sum(lo)+span/4,sum(hi)-span/8
        if case%3==0:
            a=b=(a+b)/2
        ds = [F(int(x),8) for x in rng.integers(-40,41,n)]
        if case%6==0:
            ds = [F(-2)]*n
        vals = [sum(x*y for x,y in zip(w,ds))/sum(w) for w in vertices(lo,hi,a,b)]
        row = Row(n,np.arange(n),np.array(lo,dtype=float),np.array(hi,dtype=float),0.,float(a),float(b))
        d = np.array(ds,dtype=float)
        order = np.argsort(d)
        lower,upper = -row.support(-d,order),row.support(d,order[::-1])
        assert F(lower)<=min(vals)<=max(vals)<=F(upper)
        assert max(float(min(vals))-lower,upper-float(max(vals)))<2e-10


def synthetic_writer_checks():
    torch,api = r.qeval(r.QEV)
    assert torch.backends.cpu.get_cpu_capability()=="AVX2"
    rng = np.random.default_rng(82112)
    for v in (49152,151936):
        z = rng.normal(size=v).astype("<f4")*4
        z[:4] = z.max()
        z[-1] = -1000
        a,b = (rng.normal(size=v).astype("<f4") for _ in range(2))
        ab = prepare_pair(a,b)
        p = np.exp(r.normalized(z))
        truth = float(np.sum(p*(r.normalized(b)-r.normalized(a))))
        x = np.exp(z.astype(float)-float(z.max()))
        for bits in (4,8):
            k = r.topk_width(v,bits)
            head = api["topk_of"](torch.from_numpy(z).log_softmax(-1),k)
            ids,lp,tail = head.ids.numpy(),head.logprobs.numpy(),float(head.tail)
            for mode in ("offset","avx2","ideal"):
                obs = ideal(z,k) if mode=="ideal" else physical(ids,lp,tail,v,mode)
                target = p if mode=="ideal" else x
                assert np.all(obs.lower<=target) and np.all(target<=obs.upper)
                assert obs.minimum<=float(np.sum(target))<=obs.maximum or (mode=="ideal" and abs(target.sum()-1)<1e-14)
                lo,hi = obs.pair(ab)
                assert lo<=truth<=hi


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch",action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O")
    exact_boxes()
    if args.torch:
        synthetic_writer_checks()
    print("Passed exact rational vertex enumeration" + (" and synthetic pinned writer checks." if args.torch else "."))

