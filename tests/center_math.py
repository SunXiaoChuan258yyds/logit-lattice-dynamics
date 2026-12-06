"""Finite numerical checks for the logit-origin certificate and its boundary cases."""
from itertools import product
from math import exp, expm1, fsum, isclose, log, log1p
from random import Random
from struct import pack, unpack


def dot(x, y):
    return fsum(a * b for a, b in zip(x, y))


def probabilities(z):
    weights = [exp(x - max(z)) for x in z]
    return [x / fsum(weights) for x in weights]


def kl(p, error):
    mean = dot(p, error)
    return log1p(fsum(w * expm1(x - mean) for w, x in zip(p, error)))


def vertices(radius):
    return [tuple(s * d for s, d in zip(signs, radius))
            for signs in product((-1, 1), repeat=len(radius))]


def worst(p, radius):
    return max(kl(p, e) for e in vertices(radius))


def coefficient(p, z, origin):
    d = [abs(x - origin) for x in z]
    return dot(p, [x*x for x in d]) - min(dot(p, e)**2 for e in vertices(d))


def close(a, b, tolerance=2e-12):
    assert isclose(a, b, rel_tol=tolerance, abs_tol=tolerance), (a, b)


def check_finite_certificate():
    rng = Random(574031)
    for z in ([2.], [0., 0.], [-1.2, .2, 2.1], [1000., 1000.5, 1001.75, 1002.]):
        p = probabilities(z)
        mu = dot(p,z)
        for a in (mu, min(z), max(z), mu - 2):
            for u, tau in ((0., 0.), (0., .07), (.002, 0.), (.19, .02), (.5, .5)):
                rad = [u*abs(x-a) + tau for x in z]
                upper = .5 * dot(p, [t*t*exp(t) for t in rad])
                exact = worst(p, rad)
                assert -2e-14 <= exact <= upper + 2e-13
                for _ in range(4):
                    e = [rng.uniform(-t, t) for t in rad]
                    d = kl(p,e)
                    assert d <= exact + 1e-13
                    q = probabilities([x+di for x, di in zip(z,e)])
                    close(d, dot(p, [log(pi/qi) for pi,qi in zip(p,q)]))
                    mean = dot(p,e)
                    for y, (pi,qi) in enumerate(zip(p,q)):
                        loss_change = log(pi/qi)
                        close(loss_change, d + mean - e[y])
                        allowance = sum(abs(w - (i==y))*t for i,(w,t) in enumerate(zip(p,rad)))
                        assert abs(loss_change-d) <= allowance + 1e-12
        if len(set(z)) == 1:
            close(worst(p, [0.]*len(z)), 0.)


def check_small_precision():
    z = (-1.4, .2, 1.7, 2.1)
    p = probabilities(z)
    mu = dot(p,z)
    variance = dot(p, [(x-mu)**2 for x in z])
    close(coefficient(p,z,mu), variance)
    for u in (.04, .005, .0005):
        witness = kl(p, [u*(x-mu) for x in z])
        for a in (mu, min(z), max(z), mu-1/u, mu+1/u):
            admissible = [u*(x-a) for x in z]
            close(kl(p, admissible), witness)
            assert worst(p,[abs(x) for x in admissible]) + 1e-14 >= witness
        measured = worst(p,[u*abs(x-mu) for x in z])
        upper = .5*dot(p, [(u*abs(x-mu))**2*exp(u*abs(x-mu)) for x in z])
        assert witness <= measured + 1e-14 <= upper + 2e-14
        # Uniform lower witness and explicit upper bound squeeze the minimized risk.
        assert abs(witness/(.5*u*u*variance)-1) < 3*u
        assert upper/witness < 1 + 6*u
    for a in (mu, min(z), max(z), -3.):
        u = .0002
        observed = 2*worst(p,[u*abs(x-a) for x in z])/u**2
        assert abs(observed-coefficient(p,z,a)) < .001*max(1,coefficient(p,z,a))


def check_bf16_examples():
    def cast(value):
        bits = unpack(">I", pack(">f", value))[0]
        # Retain the nearest of the two BF16 neighbours, rounding ties to even.
        high = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
        return unpack(">f", pack(">I", high << 16))[0]

    u, tau = 2.**-8, 2.**-134
    assert cast(1+u) == 1 and cast(1+3*u) == 1+4*u
    assert cast(tau) == 0 and cast(3*tau) == 4*tau
    for z in ((1+u, 1+3*u, -1-u), (0., 0., 2.25), (-3*tau, tau, 4*tau)):
        p = probabilities(z)
        e = [cast(x)-x for x in z]
        rad = [u*abs(x)+tau for x in z]
        assert all(abs(v) <= t for v,t in zip(e,rad))
        assert kl(p,e) <= .5*dot(p,[t*t*exp(t) for t in rad])+1e-16
        if z[0] == z[1]:
            assert e[0] == e[1]


def check_examples():
    binary=(-1.5, 2.)
    p=probabilities(binary)
    for u in (.02,.7):
        expected=worst(p,[0., u*(binary[1]-binary[0])])
        for i in range(21):
            a=binary[0]+(binary[1]-binary[0])*i/20
            close(worst(p,[u*abs(x-a) for x in binary]),expected)
    for middle in (0., .0001):
        z = (0., middle, 1.1)
        p = probabilities(z)
        mu = dot(p,z)
        vmax = coefficient(p,z,max(z))
        vm = coefficient(p,z,mu)
        assert vmax > vm
        if middle == 0.:
            close(vmax,2*p[0]*z[-1]**2)
            close(vm,2*p[0]*p[2]*z[-1]**2)
    p=(.5,.5)
    e=(-.2,.2)
    d=kl(p,e)
    assert d+dot(p,e)-e[1] < 0 < d+dot(p,e)-e[0]


if __name__ == "__main__":
    check_finite_certificate()
    check_small_precision()
    check_bf16_examples()
    check_examples()
    print("Finite certificates, uniform lower witnesses, leading coefficients, ties, binary origins, and hard-label corrections passed.")
