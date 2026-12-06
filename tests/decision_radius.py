"""Independent binary and finite-dimensional checks for conditional label-shift radii."""
from fractions import Fraction
from itertools import product
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.decision_radius import BUDGET, crossing, partition, selective_radius


def exact_replacement(debt, drops):
    """Enumerate box vertices with at most one fractional coordinate on the active plane."""
    costs=[]
    for free in range(len(drops)):
        others=[i for i in range(len(drops)) if i!=free]
        for capacities in product((0,1),repeat=len(others)):
            released=sum(cap*drops[i] for i,cap in zip(others,capacities))
            remaining=max(0,debt-released)
            if remaining<=drops[free]:
                fraction=remaining/drops[free] if remaining else 0
                costs.append((sum(capacities)+fraction)/len(drops))
    return min(costs) if costs else None


def replacement_cases():
    # Multiplying the fractional allocation back by its capacity rounds below
    # this debt. A subsequent zero-capacity context cannot invalidate feasibility.
    debt,capacity=.21619913629741405,.7638705756878994
    assert selective_radius([debt,0],[capacity,0])==debt/capacity/2
    assert selective_radius([math.nextafter(.5,1.)],[.5]) is None
    assert selective_radius([.1,.2],[.2,.1])==1.
    for drops in product(map(Fraction,("0","0.25","0.5","1")),repeat=3):
        for debt in map(Fraction,("0","0.125","0.625","1","1.5","2","3","3.125")):
            # Individual teacher margins may have opposite signs within the same group.
            margins=np.array([-.25,.375,float(debt)-.125])
            result=selective_radius(margins,np.array(drops,dtype=float))
            exact=exact_replacement(debt,drops)
            if exact is None:
                assert result is None,(drops,debt,result)
            else:
                assert result is not None and abs(result-float(exact))<1e-13,(drops,debt,result,exact)


def entropy_cases():
    # A binary conditional law crosses a two-token budget at a unique probability.
    # Evaluate KL directly there rather than reproducing the bisection.
    for baseline,threshold in ((.75,.5),(.2,.45),(.73,.16),(.37,.82)):
        logp=np.log([[1-baseline,baseline]])
        d=BUDGET+np.array([[-threshold,1-threshold]])
        sign,bracket,trace=crossing(logp,d)
        assert sign==(1 if baseline>threshold else -1)
        exact_tilt=sign*math.log((baseline/(1-baseline))/(threshold/(1-threshold)))
        exact_kl=(threshold*math.log(threshold/baseline)+
                  (1-threshold)*math.log((1-threshold)/(1-baseline)))
        left,right=bracket
        assert left-1e-13<=exact_tilt<=right+1e-13
        logzl,ml,logzr,mr=trace[0]
        assert ml>=-1e-13 and mr<=1e-13
        assert -logzl-1e-13<=exact_kl<=-right*mr-logzr+1e-13

    # Each context is normalized separately. One opposite-sign row can be left
    # entirely unchanged at the optimum if both of its token losses coincide.
    p=np.array([[.3,.7],[.9,.1]])
    scores=np.array([[-1.,2.],[-.2,-.2]])
    logp=np.log(p)
    sign,bracket,trace=crossing(logp,BUDGET+scores)
    assert sign==1
    optimum=np.array([.6,.4])  # first-row tilted mean = +.2
    exact=.5*sum(x*math.log(x/y) for x,y in zip(optimum,p[0]))
    dual=-trace[:,0].mean()
    primal=-bracket[1]*trace[:,3].mean()-trace[:,2].mean()
    assert dual-1e-13<=exact<=primal+1e-13
    _,means=partition(logp,scores,bracket[1])
    assert abs(means[1]+.2)<1e-13 and abs(means[0]-.2)<1e-6


if __name__=="__main__":
    replacement_cases()
    entropy_cases()
    print("Verified 512 exact replacement cases, three floating-point boundaries and five conditional entropy projections.")
