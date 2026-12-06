"""Independent vertex and fractional-edge oracles for binary rounding cells."""

from decimal import Decimal, localcontext
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.cell_readback import SharedPhase, cell_bounds


def score(p, e):
    # Evaluate the oracle relative to one selected endpoint for shift invariance.
    centered = e-p@e
    return np.log1p(np.sum(p*(np.expm1(centered)-centered)))


def oracle(p, lo, hi):
    active = np.flatnonzero(lo < hi)
    vertices = []
    relaxed = -np.inf
    for bits in product((0,1), repeat=len(active)):
        e = lo.copy()
        upper = np.asarray(bits, dtype=bool)
        e[active[upper]] = hi[active[upper]]
        value = score(p,e)
        vertices.append(value)
        relaxed = max(relaxed,value)
        for j in active[~upper]:
            # Compare every fractional edge, independently of the slope order.
            z = p@np.exp(e)
            cost = p[j]*(hi[j]-lo[j])
            growth = p[j]*(np.exp(hi[j])-np.exp(lo[j]))
            change = (growth/cost-z)/growth
            if 0 < change < 1:
                relaxed = max(relaxed,value+np.log1p(change*growth/z)-change*cost)
    return np.asarray(vertices),relaxed


def test_binary_cells():
    rng = np.random.default_rng(61208)
    for k in range(2,8):
        for trial in range(12):
            p = rng.dirichlet(np.full(k,.85))
            lo = rng.uniform(-1.6,.5,k)
            hi = lo+rng.uniform(.02,1.8,k)
            if trial%3 == 0:
                lo[:2],hi[:2] = -.5,.45
            if trial%4 == 0:
                hi[0] = lo[0]
            read = rng.random(k) < .35
            d = np.where(rng.random(k)<.5,lo,hi)
            left = np.where(read,d,lo)
            right = np.where(read,d,hi)
            values,relax = oracle(p,left,right)
            small,feasible,bound = cell_bounds(p,lo,hi,read,d)
            tol = 1e-13
            assert abs(small-min(values)) < tol
            assert min(abs(values-feasible)) < tol
            assert feasible <= max(values)+tol <= bound+2*tol
            assert bound <= relax+tol
            assert bound-feasible <= max((p*(right-left))**2)/8+2*tol
            # Deterministic certificates depend only on the order of endpoint slopes.
            offset = 4.5
            shifted = cell_bounds(p,lo+offset,hi+offset,read,d+offset)
            np.testing.assert_allclose(shifted,(small,feasible,bound),atol=2e-13)


def test_worst_observed_endpoints():
    rng = np.random.default_rng(9931)
    for _ in range(12):
        k=5
        p = rng.dirichlet(np.ones(k))
        lo = -rng.uniform(.01,1.,k)
        hi = rng.uniform(.01,1.,k)
        read = np.arange(k)<3
        widths = []
        for bits in product((0,1),repeat=sum(read)):
            d = lo.copy()
            d[read] = np.where(bits,hi[read],lo[read])
            vertices,_ = oracle(p,np.where(read,d,lo),np.where(read,d,hi))
            widths.append(np.ptp(vertices))
        assert max(widths) <= max(widths[0],widths[-1])+4e-14


def test_uniform_grid_and_positive_floor():
    z = np.array([0.,np.log(2.)])
    p = np.array([1/3,2/3])
    step = 2*np.log(2.)
    phase = (z+np.log(2.)/2)/step
    l = -phase*step
    h = l+step
    expected = np.log(5/3)-2*np.log(2.)/3
    assert expected > .04
    np.testing.assert_allclose(cell_bounds(p,l,h)[0],expected,atol=2e-15)
    for fractions in (np.array([.1,.63,.45,.2]),np.array([.21,.21,.35,.78])):
        lo = -fractions*step
        hi = lo+step
        p = np.array([.25,.13,.22,.4])
        vertices,_ = oracle(p,lo,hi)
        common = [score(p,np.where(fractions>a,hi,lo)) for a in np.r_[-1.,fractions,1.]]
        np.testing.assert_allclose(min(common),min(vertices),atol=2e-14)
        assert cell_bounds(p,lo,hi)[0] > 0
    assert abs(cell_bounds(p,-np.full(4,.25),np.full(4,.75))[0]) < 1e-14


def test_small_cells():
    # A positive floor that would disappear in direct log(Z)-p.e.
    with localcontext() as ctx:
        ctx.prec=65
        d=Decimal
        p=np.array([.5,.5])
        lo=np.array([-3e-9,-1e-9])
        hi=np.array([1e-9,3e-9])
        true=((d('1e-9').exp()+(-d('1e-9')).exp())/2).ln()
        result=cell_bounds(p,lo,hi)
        assert result[0] > 0
        np.testing.assert_allclose(result[0],float(true),rtol=1e-6,atol=0.)
    p=np.array([1.])
    low,feasible,upper=cell_bounds(p,np.array([-.2]),np.array([.3]))
    assert abs(low)<2e-15 and abs(feasible)<2e-15 and upper>=-2e-15


def test_phase_queries():
    @lru_cache(None)
    def depth(sequence):
        if len(set(sequence)) == 1:
            return 0
        return 1+min(max(depth(sequence[:q]),depth(sequence[q:]))
                     for q in range(1,len(sequence)))
    for size in range(1,8):
        for seq in product((0,1,2),repeat=size):
            runs = 1+sum(a!=b for a,b in zip(seq,seq[1:]))
            assert depth(seq) == (runs-1).bit_length()
    n=160
    rng=np.random.default_rng(80021)
    p=rng.dirichlet(np.ones(n))
    lo=-rng.uniform(.05,.95,n)
    hi=rng.uniform(.04,1.2,n)
    r=rng.choice(np.linspace(0,1,133),n)
    r[:2]=[0.,1.]
    problem=SharedPhase(p,lo,hi,r)
    for state,(a,b) in enumerate(zip(np.r_[0.,problem.cuts],np.r_[problem.cuts,1.])):
        bits=(a+b)/2 >= 1-r
        vals=np.where(bits,hi,lo)
        assert abs(problem.losses[state]-score(p,vals)) < 5e-14
        for guard in (0.,.003,1.):
            g=np.median(problem.losses)
            verdict=np.where(problem.losses+guard <= g,"accept",
                             np.where(problem.losses-guard>g,"reject","tie"))
            runs = 1+int(np.count_nonzero(verdict[:-1] != verdict[1:]))
            for by_runs in (False,True):
                count,status,left,right=problem.audit(g,lambda block:bits[64*block:64*(block+1)],
                                                      guard,by_runs=by_runs)
                assert status==verdict[state] and left<=problem.losses[state]<=right
                if by_runs:
                    assert count <= (runs-1).bit_length()


def test_finite_codebooks():
    rng=np.random.default_rng(1785)
    for k in range(2,7):
        for _ in range(8):
            p=rng.dirichlet(np.ones(k))
            books=[np.unique(rng.integers(-6,7,rng.integers(1,5)))/4 for _ in range(k)]
            values=[score(p,np.array(e)) for e in product(*books)]
            events=sorted(((np.exp(b)-np.exp(a))/(b-a),i,j+1)
                          for i,book in enumerate(books)
                          for j,(a,b) in enumerate(zip(book,book[1:])))
            e=np.array([book[0] for book in books])
            minima=[score(p,e)]
            pos=np.zeros(k,dtype=int)
            for _,i,new in events:
                assert pos[i]+1==new
                pos[i]=new
                e[i]=books[i][new]
                minima.append(score(p,e))
            assert abs(min(minima)-min(values))<2e-14
            extreme=[np.unique([book[0],book[-1]]) for book in books]
            assert abs(max(score(p,np.array(x)) for x in product(*extreme))-max(values))<2e-14
            r=rng.uniform(0,1,k)
            r[0]=0
            grid=[np.arange(-1,3)-f for f in r]
            full=min(score(p,np.array(e)) for e in product(*grid))
            near=cell_bounds(p,-r,np.where(r==0,0.,1-r))[0]
            assert abs(full-near)<2e-14
    z=np.array([.25,1.25])
    p=np.exp(z)/np.exp(z).sum()
    near=cell_bounds(p,np.array([0,0])-z,np.array([1.,1.5])-z)[0]
    assert near>0 and score(p,np.array([-1.,0])-z) < 1e-14
    # A fixed observed value prevents the common shift used in the uniform-grid proof.
    z=np.array([.1,.9])
    p=np.exp(z)/np.exp(z).sum()
    adj=min(score(p,np.array([.9,x])) for x in (-.9,.1))
    assert score(p,np.array([.9,1.1])) < adj


if __name__ == "__main__":
    test_binary_cells()
    test_worst_observed_endpoints()
    test_uniform_grid_and_positive_floor()
    test_small_cells()
    test_phase_queries()
    test_finite_codebooks()
    print("Binary grid minima, feasible maxima, relaxation, query transcripts, and small-cell floors passed.")
