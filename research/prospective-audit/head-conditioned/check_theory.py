"""Independent synthetic checks of signs, clipped intervals, residual correction and native endpoints."""
from fractions import Fraction
import math
import unittest

import numpy as np
from reader import certified_lower, prepare


class TheoryTest(unittest.TestCase):
    def test_certified_bounds_cover_native_compatible_hidden_and_noise(self):
        rng=np.random.default_rng(7031)
        A=np.column_stack((rng.normal(size=(32,3)),np.ones(32)))
        actual=np.array([.2,-.4,.3,-6.])
        eps=.017
        t=A@actual+rng.uniform(-eps,eps,32)
        lo=t-rng.uniform(.01,.2,32);hi=t+rng.uniform(.01,.2,32)
        lo[::7]=-np.inf
        S,X,cf,mid,H,q=prepare(A,lo,hi,eps,np.arange(32))
        self.assertGreaterEqual(H,np.max(abs(actual)))
        for c in (rng.normal(size=32),np.ones(32),-np.ones(32)):
            for lam in (np.zeros(len(S)),rng.normal(size=len(S))):
                bound=certified_lower(A,c,lo,hi,eps,S,lam,H)
                for j in range(100):
                    x=actual+rng.normal(0,.002,4)
                    y=A@x+rng.uniform(-.005,.005,32)
                    if np.all((lo<=y)&(y<=hi)):
                        w=np.exp(y)
                        self.assertLessEqual(bound, np.average(c,weights=w))
    def test_numerical_infimum_against_independent_grid(self):
        from reader import minimize_terms
        c=np.array([-2.,0.,1.,3.]);a=np.array([.1,.01,.3,-.6])
        lo=np.array([-4.,-3.,-2.,-1.]);hi=lo+2
        _,value=minimize_terms(c,a,lo,hi,np.exp(lo),np.exp(hi))
        brute=0.
        for g,s,l,u in zip(c,a,lo,hi):
            xs=np.linspace(l,u,10001)
            brute+=min(g*math.exp(x)-s*x for x in xs)
        self.assertGreaterEqual(brute,value-1e-14)
        self.assertLess(brute-value,1e-7)


if __name__=="__main__":
    unittest.main(verbosity=2)
