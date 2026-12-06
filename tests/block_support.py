"""Exhaustive block support checks with an independent all-segments relaxation."""

import itertools
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from block_support import block_bounds, phase_block_support


def moments(p,states):
    states=np.asarray(states)
    return np.column_stack((states@p,np.exp(states)@p))


def audit(supports):
    z=block_bounds(supports)
    states=list(itertools.product(*(range(len(s)) for s in supports)))
    sums=np.array([sum(s[i] for s,i in zip(supports,state)) for state in states])
    losses=np.log(sums[:,1])-sums[:,0]
    relaxed=losses.max()
    for i,(x,y) in enumerate(sums):
        dx,dy=(sums[i+1:]-[x,y]).T
        interior=(dx!=0)&(dy!=0)
        dx,dy=dx[interior],dy[interior]
        slope=dy/dx
        u=(slope-y)/dy
        inside=(slope>0)&(u>0)&(u<1)
        if np.any(inside):
            relaxed=max(relaxed,np.max(np.log(slope[inside])-x-u[inside]*dx[inside]))
    np.testing.assert_allclose([z.minimum,z.upper_bound],[losses.min(),relaxed],atol=2e-13,rtol=2e-13)
    for val,choice in ((z.minimum,z.argmin),(z.feasible_maximum,z.argmax)):
        assert abs(val-losses[states.index(choice)])<2e-13
    assert z.feasible_maximum-2e-13<=losses.max()<=z.upper_bound+2e-13
    assert z.upper_bound-z.feasible_maximum<=z.edge_gap+2e-13
    return z


def main():
    rng=np.random.default_rng(50870)
    for _ in range(210):
        chunks=rng.integers(1,4,size=rng.integers(1,5))
        p=rng.dirichlet(np.ones(sum(chunks)))
        blocks=np.split(p,np.cumsum(chunks)[:-1])
        supports=[moments(b,rng.normal(size=(rng.integers(1,5),len(b)))) for b in blocks]
        audit(supports)

    # Endpoints of the same ordinate or abscissa, zero-mass block, duplicate states.
    audit([np.array([[0.,1.],[0.,2.],[1.,1.],[1.,2.],[1.,2.]]),np.zeros((2,2))])
    delta=1.
    z=audit([moments(np.array([1.]),[[0.],[delta]])])
    r=delta/math.expm1(delta)
    assert abs(z.upper_bound-(r-1-math.log(r)))<2e-15 and abs(z.feasible_maximum)<1e-15
    assert z.split_block==0
    # The required aggregate ordinate may be attained by a different subset
    # on a tied upper face even when a chosen edge prefix is fractional.
    v=1-1/math.expm1(1.)
    z=audit([moments(np.array([m]),[[0.],[1.]]) for m in (1-v,v)])
    assert abs(z.upper_bound-(math.log1p(v*math.expm1(1.))-v))<2e-15

    # The legal middle phase maximizes the discrete KL, strictly below the chord.
    r=np.array([.49,.51])
    p=np.exp(r)/np.exp(r).sum()
    support=phase_block_support(p,-r,1-r,r)
    z=audit([support])
    assert z.argmax==(1,) and z.upper_bound>z.feasible_maximum>z.minimum
    assert z.feasible_maximum-z.minimum>.115
    u=2.**-24
    center=np.float32(-27*u/4)
    raw=np.array([.5-6*u,10.5],dtype=np.float32)
    exact=raw.astype(float)-float(center)
    rounded=exact.astype(np.float32).astype(float)
    frac=rounded%1
    assert frac[0]>frac[1] and (exact%1)[0]<(exact%1)[1]
    low=np.floor(rounded)-exact
    path=phase_block_support(p,low,low+1,frac)
    slopes=np.diff(path[:,1])/np.diff(path[:,0])
    assert slopes[0]>slopes[1]
    for _ in range(90):
        p=rng.dirichlet(np.ones(6))
        r=np.round(rng.random(6),1)
        supports=[]
        free=[]
        partial=[]
        propagated=[]
        for ids in (slice(0,3),slice(3,None)):
            step=rng.uniform(.3,2.)
            eta=rng.uniform(-.1,.1)
            lo,hi=eta-step*r[ids],eta+step*(1-r[ids])
            q=r[ids]
            # Enumerate phase states directly from the threshold intervals.
            cuts=sorted({0.,1.,*(1-q[(q>0)&(q<1)])})
            direct=[np.where((a+b)/2>=1-q,hi,lo) for a,b in zip(cuts,cuts[1:])]
            s=phase_block_support(p[ids],lo,hi,q)
            np.testing.assert_allclose(s,moments(p[ids],direct),atol=2e-15)
            supports.append(s)
            observed=int(rng.integers(len(direct)))
            coord=int(rng.integers(3))
            keep=np.array([e for e in direct if e[coord]==direct[observed][coord]])
            partial.append(moments(p[ids],keep))
            for mass,values in zip(p[ids],keep.T):
                propagated.append(moments(np.array([mass]),np.unique(values)[:,None]))
            for mass,l,h,frac in zip(p[ids],lo,hi,q):
                e=[h] if frac==1 else [l] if frac==0 else [l,h]
                free.append(moments(np.array([mass]),np.array(e)[:,None]))
        assert abs(audit(supports).minimum-block_bounds(free).minimum)<5e-14
        assert abs(audit(partial).minimum-block_bounds(propagated).minimum)<5e-14

    for _ in range(45):
        p=rng.dirichlet(np.ones(8))
        support=[]
        free=[]
        spread=0.
        for idx in (slice(0,4),slice(4,None)):
            q=rng.uniform(.01,.99,4)
            delta=rng.uniform(.3,1.8)
            eta=rng.normal(scale=.02,size=4)
            lo=eta-delta*q
            hi=lo+delta
            support.append(phase_block_support(p[idx],lo,hi,q))
            for a,b,c in zip(p[idx],lo,hi):
                free.append(moments(np.array([a]),[[b],[c]]))
            spread=max(spread,np.ptp(eta))
        excess=block_bounds(support).minimum-block_bounds(free).minimum
        assert -1e-14<=excess<=spread+1e-14

    # Two distinct tiny centering residuals reverse the first two slopes.
    d=.001
    r=np.array([.5+d,.5-d])
    mass=np.array([1e-6,1e-6])
    lo=-r+np.array([2*d,-2*d])
    hi=lo+1
    anchor=math.log(math.expm1(1.))-.5
    fixed=moments(np.array([1-mass.sum()]),[[anchor]])
    s=phase_block_support(mass,lo,hi,r)
    slopes=np.diff(s[:,1])/np.diff(s[:,0])
    assert slopes[0]>slopes[1]
    local=audit([s,fixed])
    free=audit([moments(mass[i:i+1],[[lo[i]],[hi[i]]]) for i in range(2)]+[fixed])
    assert 0<local.minimum-free.minimum<4*d
    print("Block supports, fractional maximum, attained witnesses and phase corrections passed.")


if __name__=="__main__":
    main()
