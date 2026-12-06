"""Independent vertex checks and interval verification of the finite-u example."""

from decimal import Decimal, localcontext
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.finite_center import (certified_grid, dual_lower, fixed_center,
                                       optimize_center, probabilities, range_upper, rounded_cost_bounds)


class Interval:
    """Decimal endpoints widened after each operation, including elementary functions."""
    def __init__(self, lo, hi=None):
        self.lo = Decimal(lo)
        self.hi = self.lo if hi is None else Decimal(hi)

    @classmethod
    def enclose(cls, lo, hi):
        return cls(lo.next_minus(), hi.next_plus())

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __add__(self, other):
        return self.enclose(self.lo+other.lo, self.hi+other.hi)

    def __sub__(self, other):
        return self + (-other)

    def __mul__(self, other):
        values = [x*y for x in (self.lo, self.hi) for y in (other.lo, other.hi)]
        return self.enclose(min(values), max(values))

    def __truediv__(self, other):
        assert other.lo > 0
        return self * self.enclose(1/other.hi, 1/other.lo)

    def exp(self):
        return self.enclose(self.lo.exp(), self.hi.exp())

    def log(self):
        return self.enclose(self.lo.ln(), self.hi.ln())

    def sqrt(self):
        return self.enclose(self.lo.sqrt(), self.hi.sqrt())


def test_exact_example():
    with localcontext() as ctx:
        ctx.prec = 55
        I = Interval
        exponents = (0, 2, 2, 2, 3, 3)
        z = [I(k)*I(2).log() for k in exponents]
        p = [I(2**k)/I(29) for k in exponents]
        q = I(2).sqrt()
        a = (I(9)*(I(24)+I(16)*q)/(I(20)*(I(1)+I(2)*q))).log()
        mu = I(72)*I(2).log()/I(29)
        def kl(center, signs):
            e = [(x-center)*I(s)/I(2) for x, s in zip(z, signs)]
            return sum((w*x.exp() for w, x in zip(p, e)), I(0)).log() - sum(
                (w*x for w, x in zip(p, e)), I(0))
        signs = list(product((-1, 1), repeat=len(z)))
        winners = {(-1, 1, 1, 1, -1, 1), (-1, 1, 1, 1, 1, -1)}
        val = kl(a, (-1, 1, 1, 1, -1, 1))
        assert I("0.0316699275391").lo < val.lo < val.hi < I("0.0316699275392").hi
        assert max(kl(a, v).hi for v in signs if v not in winners) < val.lo
        assert max(kl(mu, v).lo for v in signs) > I("0.0317115206178").lo
        assert max(kl(a, (s,)*6).hi for s in (-1, 1)) < I("0.031361645322").lo


def brute(p, radii):
    signs = np.array(list(product((-1., 1.), repeat=len(p))))
    errors = signs*radii
    normalizers = np.exp(errors)@p
    return np.max(np.log(normalizers) - errors@p)


def test_sharp_split_constant():
    # Decimal calculation uses all possible positive counts for three equal logits.
    with localcontext() as ctx:
        ctx.prec = 70
        d = Decimal
        ratios = []
        for t in map(d, ("0.1", "0.001", "0.000001")):
            growth = (2*t).exp()-1
            def value(mass):
                return (1+mass*growth).ln()-2*t*mass
            continuous_optimum = 1/(2*t)-1/growth
            upper = value(continuous_optimum)
            vertex = max(value(d(count)/3) for count in range(4))
            sharp_bound = (t/3)**2/2
            ratios.append((upper-vertex)/sharp_bound)
            b = fixed_center(np.full(3, 1/3), np.full(3, float(t)))
            assert b.split is not None
            np.testing.assert_allclose((b.upper, b.lower),
                                       (float(upper), float(vertex)), rtol=2e-11, atol=0)
        assert 0 < ratios[0] < ratios[1] < ratios[2] <= 1
        assert ratios[2] > d("0.99999")


def test_bounds():
    rng = np.random.default_rng(2139)
    worst_split = False
    for k in range(1, 9):
        for _ in range(8):
            z = rng.normal(0, 2, size=k)
            p = probabilities(z)
            u, tau = rng.uniform(.05, 1.), rng.uniform(0, .1)
            a = rng.uniform(z.min()-.2, z.max()+.2)
            t = u*np.abs(z-a)+tau
            v = brute(p, t)
            assert v <= range_upper(t)+2e-12
            b = fixed_center(p, t)
            assert b.lower-2e-12 <= v <= b.upper+2e-12
            if b.split is None:
                assert abs(b.upper-v) < 2e-12
            else:
                worst_split = True
                s = 2*p[b.split]*t[b.split]
                # Two radii s/2 have range s, giving log Specht(exp(s)).
                sharp_envelope = range_upper(np.array([s/2, s/2]))
                assert b.upper-b.lower <= sharp_envelope+2e-12
                assert sharp_envelope <= s*s/8+2e-12
            lo, hi = rounded_cost_bounds(p, t, .03)
            assert lo-1e-12 <= v <= hi+1e-12 and hi-lo < .03000000001
            dual = dual_lower(z, p, b.error, u, tau)
            assert all(dual <= brute(p, u*np.abs(z-x)+tau)+2e-12
                       for x in (z.min(), z.max(), a))
    assert worst_split
    p = np.array([.5, .5])
    tied = fixed_center(p, np.ones(2))
    assert tied.upper > brute(p, np.ones(2))+.005
    z = np.array([-1., .5, 1.2, 1.5])
    p = probabilities(z)
    a, lo, hi = certified_grid(z, .35, .003, .03)
    grid = np.linspace(z.min(), z.max(), 101)
    assert lo <= min(brute(p, .35*np.abs(z-v)+.003) for v in grid) <= hi+.0002
    assert brute(p, .35*np.abs(z-a)+.003) <= hi and hi-lo <= .03+1e-12
    c, dl, b = optimize_center(z, .35, .003)
    assert dl-2e-12 <= brute(p, .35*np.abs(z-c)+.003) <= b.upper+2e-12
    assert np.allclose([fixed_center(p, np.zeros(4)).lower,
                        fixed_center(p, np.zeros(4)).upper], 0)


if __name__ == "__main__":
    test_exact_example()
    test_sharp_split_constant()
    test_bounds()
    print("Finite box brackets, sharp fractional rounding, global bounds, and interval example passed.")
