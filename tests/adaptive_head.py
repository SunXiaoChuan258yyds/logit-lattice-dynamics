"""Independent finite examples for the one-sided adaptive-head code and numerical bridge."""
import itertools
import math
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments'))
from adaptive_head import Format, GRID, decode, lattice, log_probs, prepare, sample_ids, simultaneous_radius, stratified_variances
from adaptive_head_numerics import enclose
from transfer_packet_audit import native_softmax


def test_format_and_objective():
    rng=np.random.default_rng(4809)
    for v in [3,9,40,65536,65537]:
        for bits in [16,32]:
            p=rng.dirichlet(np.ones(v))
            fmt=Format(v,bits=bits,budget=32)
            wr=prepare(p,fmt)
            y=wr.grid
            candidates=[]
            relative=[]
            for k in range(fmt.max_k+1):
                kfmt=Format(v,bits=bits,fixed_k=k,budget=fmt.budget-fmt.header)
                other=prepare(p,kfmt)
                candidates.append(Fraction(other.residual_units**2,other.draws))
                relative.append(Fraction(other.residual_units,other.draws))
            assert len(wr.ids)==candidates.index(min(candidates))
            assert len(prepare(p,fmt,criterion='relative').ids)==relative.index(min(relative))
            rec=decode(wr.encode(rng),fmt)
            assert len(rec.samples)==fmt.capacity(len(rec.ids)) and np.array_equal(rec.ids,wr.ids)
            assert np.all(rec.head <= y[rec.ids]/GRID)
            assert rec.mass==wr.mass and rec.mass+math.fsum(rec.head)==1.
            assert rec.expectation(np.ones(v))==1.
    w=prepare(np.array([1.,0.,0.]),Format(3,budget=15))
    assert w.mass==0. and decode(w.encode(rng),w.fmt).expectation([17.,19.,21.])==17.
    tied=prepare(np.full(8,1./8),Format(8,fixed_k=3,budget=20))
    assert np.array_equal(tied.ids,[0,1,2])


def test_variance_and_signed_extension():
    p=np.array([.374,.308,.206,.112])
    q=np.array([[2.,1.,6.,-2.],[0.,3.,1.,-1.],[4.,-2.,1.,1.]])
    fmt=Format(4,fixed_k=1,budget=10)
    wr=prepare(p,fmt)
    rr=np.diff(wr.cdf,prepend=0)/wr.residual_units
    a,b=0,1;d=log_probs(q[b])-log_probs(q[a])
    mean=math.fsum((wr.grid/GRID)*d)
    expected=0.;var=0.
    for draws in itertools.product(range(4),repeat=wr.draws):
        weight=math.prod(rr[j] for j in draws)
        rec=decode(wr.ids.tobytes()+wr.head.tobytes()+np.asarray(draws,dtype='<u2').tobytes(),fmt)
        val=rec.expectation(d)
        expected+=weight*val;var+=weight*(val-mean)**2
    assert abs(expected-mean)<2e-14
    assert abs(var-wr.pair_variances(q,[(a,b)])[0])<2e-14
    # The lower median minimizes the unsigned L1 bound over every constant here.
    tail=np.array([.2,.09,.03,.01]); lo,hi=np.sort(tail)[1:3]
    for c in np.linspace(0,.2,21):
        assert np.abs(tail-lo).sum()<=np.abs(tail-c).sum()+1e-15
    assert abs(np.abs(tail-lo).sum()-np.abs(tail-hi).sum())<1e-15
    rad=simultaneous_radius([.4,.6],[.1,.3],[10,20],[[4.],[6.]],1)
    assert abs(rad[0]-math.sqrt(math.log(40)/2*((.4*.1*4)**2/10+(.6*.3*6)**2/20)))<1e-14


def test_native_numerics():
    rng=np.random.default_rng(24)
    for n in [4,17,501,18000]:
        z=rng.uniform(-50,40,size=n).astype('f4')
        lp=log_probs(z);y=lattice(np.exp(lp))/GRID
        cert=enclose(z,observed_logp=lp,grid_p=y)
        pl,pu,zl,zu=native_softmax(z)
        # Slower outward Taylor enclosures bound both quantities independently.
        upper_tv=np.sum(np.maximum(np.abs(pl-y),np.abs(pu-y)))/2
        err=max(np.abs(lp-(z.astype(float)-zl)).max(),np.abs(lp-(z.astype(float)-zu)).max())
        assert upper_tv<=cert['tv'] and err<=cert['log_error']


def test_integer_strata():
    class WordSource:
        def __init__(self, word): self.word=word
        def integers(self,total,size,dtype): return np.full(size,self.word,dtype=dtype)
    z=np.array([[0.,2.,-1.,1.],[1.,-1.,2.,3.]])
    d=z[1]-z[0]
    for units in ([1,4,0,2],[0,1,1,0],[1,0,3,1]):
        cdf=np.cumsum(units);m=int(cdf[-1])
        for n in (1,3,7,12):
            words=[sample_ids(cdf,n,WordSource(w),stratified=True) for w in range(m)]
            values=d[np.stack(words)]
            want=values.var(axis=0).sum()/n**2
            assert abs(values.mean()-np.dot(d,units)/m)<2e-14
            assert abs(stratified_variances(cdf,n,1.,z,[(0,1)])[0]-want)<2e-14
            assert want<=np.average((d-np.average(d,weights=units))**2,weights=units)/n+1e-14


if __name__=='__main__':
    test_format_and_objective();test_variance_and_signed_extension();test_native_numerics();test_integer_strata()
    print('adaptive head: exhaustive objectives and packet variance, indexing, mass, radius and native error checks passed')

