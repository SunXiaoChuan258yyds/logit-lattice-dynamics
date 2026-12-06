"""Check the joint certificate against vertices and all edges of small cubes."""

from decimal import Decimal, localcontext
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.joint_cert import joint_bounds


def vertex_value(p, error, eps):
    positive = p > 0
    log_z = np.logaddexp.reduce(np.log(p[positive]) + error[positive])
    return log_z - (1-eps)*(p @ error) - eps*error.min()


def enumerate_vertices(p, t, eps):
    return max(vertex_value(p, np.asarray(signs)*t, eps)
               for signs in product((-1, 1), repeat=len(p)))


def relaxed_edges(p, t, eps):
    """Independently inspect every edge of every pinned cube, without sorting."""
    best = -np.inf
    for pin in range(len(p)):
        for bits in product((0, 1), repeat=len(p)):
            if bits[pin]:
                continue
            e = (2*np.array(bits)-1)*t
            z0 = p @ np.exp(e)
            m0 = p @ e
            value = np.log(z0) - (1-eps)*m0 + eps*t[pin]
            best = max(best, value)
            for i in range(len(p)):
                if i == pin or bits[i] or p[i]*t[i] == 0 or eps == 1:
                    continue
                gain = p[i]*(np.exp(t[i]) - np.exp(-t[i]))
                cost = (1-eps)*2*p[i]*t[i]
                x = (gain/cost - z0)/gain
                if 0 < x < 1:
                    best = max(best, value + np.log1p(x*gain/z0) - cost*x)
    return best


def test_small_boxes():
    rng = np.random.default_rng(30617)
    for n in range(2, 7):
        for draw in range(12):
            p = rng.dirichlet(np.full(n, .7))
            t = rng.uniform(0, 2., n)
            if draw % 4 == 0:
                t[::2] = 0
            if draw % 5 == 0:
                t[:] = .4
            if draw % 7 == 0:
                p[0] = 0
                p /= p.sum()
            eps = [0., .001, .02, .2, .9, 1.][draw % 6]
            b = joint_bounds(p, t, eps)
            expected = enumerate_vertices(p, t, eps)
            np.testing.assert_allclose(abs(b.error), t, atol=0, rtol=0)
            assert b.error[b.token] == min(b.error)
            np.testing.assert_allclose(b.lower, vertex_value(p, b.error, eps), atol=9e-15)
            np.testing.assert_allclose(b.upper, relaxed_edges(p, t, eps),
                                       atol=9e-14, rtol=9e-14)
            assert b.lower-9e-14 <= expected <= b.upper+9e-14
            gap_bound = 0 if b.split is None else ((1-eps)*p[b.split]*t[b.split])**2/2
            assert b.upper-b.lower <= gap_bound + 9e-14
            if (1-eps)*(p @ np.exp(t)) <= 1:
                np.testing.assert_allclose(expected, b.lower, atol=9e-14)
                np.testing.assert_allclose(expected, b.upper, atol=9e-14)


def test_asymptotics():
    p = np.array([1., 1., 4.])/6
    z = np.array([0., 0., np.log(4.)])
    for a in np.linspace(0, np.log(4.), 7):
        d = np.abs(z-a)
        B = p@d + max((1-2*p)*d)
        np.testing.assert_allclose(B, 2*np.log(4.)/3 + a/3)
        u, eps = .04, .025
        span = sum(sorted(d)[-2:])
        w = enumerate_vertices(p, u*d, eps)
        assert eps*u*B-1e-14 <= w <= eps*u*B+(u*span)**2/8+1e-14
        for kappa in (0., .15, 1.4, 4.):
            scores = []
            for j in range(len(p)):
                for signs in product((-1, 1), repeat=len(p)):
                    if signs[j] == -1:
                        mean = p@(d*np.array(signs))
                        scores.append(.5*(p@(d*d)+kappa*kappa-(mean-kappa)**2)
                                      + kappa*d[j])
            critical = enumerate_vertices(p, u*d, kappa*u)
            assert abs(critical-u*u*max(scores)) <= (u*span)**3/(36*np.sqrt(3))+1e-14

    # Equal radii and weights (1/2,1/4,1/4): two different adversaries
    # give strictly larger coefficients than a shared endpoint pattern.
    mass = np.array([.25, .5, .75])
    noise = 2*mass*(1-mass)
    label = mass/2
    assert max(noise+label) == .75 and max(noise)+max(label) == .875
    d = np.log(2)/2
    p = np.array([.5,.25,.25])
    u = .01
    value = enumerate_vertices(p, np.full(3,u*d), u*d/4)
    assert abs(value-.75*(u*d)**2) <= (2*u*d)**3/(36*np.sqrt(3))


def test_numerical_limits():
    for eps in (0., .3, 1.):
        assert joint_bounds([1.], [500.], eps).upper == 0
        assert joint_bounds([.5,.5], [0.,0.], eps).upper == 0
    # An omitted exponential gain can outweigh its entire remaining prefix.
    p = np.array([.8,.11,.09])
    for eps in (.1, .999999999999, 1.):
        t = np.array([697., 324., .08])
        b = joint_bounds(p, t, eps)
        val = enumerate_vertices(p, t, eps)
        assert b.lower-1e-8 <= val <= b.upper+1e-8
        np.testing.assert_allclose(b.lower, vertex_value(p, b.error, eps), atol=1e-9)
    # Direct binary64 log(Z)-mean would lose the second-order signal here.
    with localcontext() as context:
        context.prec = 64
        d = Decimal
        t = d('1e-10')
        for eps in (d(0), d('4e-11'), d('0.03')):
            vals = [(w*t.exp()+(1-w)*(-t).exp()).ln() - (1-eps)*(2*w-1)*t
                    + eps*t for w in (d(0), d(1)/3, d(2)/3)]
            exact = max(vals)
            b = joint_bounds([1/3]*3, [float(t)]*3, float(eps))
            np.testing.assert_allclose(b.lower, float(exact), atol=0, rtol=3e-13)
            assert b.upper >= b.lower and b.lower >= 0


if __name__ == "__main__":
    test_small_boxes()
    test_asymptotics()
    test_numerical_limits()
    print("Joint box/contamination shapes, exhaustive vertices, edge optima, and asymptotics passed.")
