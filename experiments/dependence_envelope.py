"""Exact phase integrals and bounds for unbiased two-neighbor logit rounding."""
from functools import lru_cache
import numpy as np


def systematic(base, weights, probs):
    """Weights are in decreasing order. Integrate the ordered systematic design."""
    if not len(weights):
        return float(np.log(base))
    last = np.cumsum(probs)
    whole = np.floor(last)
    deltas = weights - np.r_[weights[1:], 0.]
    start = base + np.dot(deltas, whole)
    return moving_sum(start, deltas, 1 - (last - whole))


def moving_sum(start, jumps, thresholds):
    order = np.argsort(thresholds, kind="stable")
    cuts = np.r_[0., thresholds[order], 1.]
    levels = start + np.r_[0., np.cumsum(jumps[order])]
    return float(np.dot(np.diff(cuts), np.log(levels)))


def conditional_bounds(base, w, r):
    """Stratify on the largest nonconstant increment before applying Jensen."""
    if not len(w):
        value = float(np.log(base))
        return value, value
    prob = r[0]
    s = 1. - prob
    tail, probs = w[1:], r[1:]
    mu = base + np.dot(w, r)
    low = np.maximum(probs - prob, 0.)
    high = np.minimum(probs, s)
    bottom, top = np.dot(tail, low), np.dot(tail, high)
    target = np.clip(s * (mu - base), bottom, top)
    mix = (target - bottom) / (top - bottom) if top > bottom else 0.
    allocations = low + mix * (high - low)
    r0 = np.clip(allocations / s, 0., 1.)
    r1 = np.clip((probs - allocations) / prob, 0., 1.)
    m0 = base + np.dot(tail, r0)
    m1 = base + w[0] + np.dot(tail, r1)
    upper = s * np.log(m0) + prob * np.log(m1)
    witness = s * systematic(base, tail, r0) + prob * systematic(base + w[0], tail, r1)
    return float(upper), float(witness)


@lru_cache(maxsize=None)
def quadrature(order):
    return np.polynomial.laguerre.laggauss(order)


def independent(base, weights, probs, order):
    # log(1+y) = int exp(-s)(1-exp(-s*y))/s ds for y>=0.
    if not len(weights):
        return float(np.log(base))
    a = weights / base
    nodes, masses = quadrature(order)
    ans = np.log(base)
    for node, mass in zip(nodes, masses):
        if mass < 1e-18:
            continue
        with np.errstate(divide="ignore"):
            log_product = np.sum(np.log1p(probs * np.expm1(-node * a)))
        ans += mass * (-np.expm1(log_product)) / node
    return float(ans)


def envelope(base, weights, probs):
    weights, probs = np.asarray(weights, dtype=float), np.asarray(probs, dtype=float)
    if base <= 0 or weights.shape != probs.shape or np.any(weights < 0) or np.any((probs < 0) | (probs > 1)):
        raise ValueError("Expected positive base, nonnegative increments and valid marginals")
    base = float(base + weights[probs == 1].sum())
    keep = (weights > 0) & (probs > 0) & (probs < 1)
    order = np.argsort(-weights[keep], kind="stable")
    w, r = weights[keep][order], probs[keep][order]
    jensen = float(np.log(base + np.dot(w, r)))
    common = moving_sum(base, w, 1-r)
    sys = systematic(base, w, r)
    upper, witness = conditional_bounds(base, w, r)
    first = independent(base, w, r, 20)
    estimate = independent(base, w, r, 40)
    delta = abs(first-estimate)
    if delta > 1e-10:
        refined = independent(base, w, r, 80)
        delta = abs(estimate-refined)
        estimate = refined
    if delta > 1e-9:
        raise ArithmeticError(f"Independent quadrature failed convergence check: {delta:g}")
    if common > min(sys, witness, estimate)+1e-9 or max(witness, sys, estimate) > upper+1e-9 or upper > jensen+1e-9:
        raise ArithmeticError("Inconsistent dependence envelope")
    return dict(common=common, systematic=sys, independent=estimate, jensen=jensen,
                conditional_upper=upper, conditional_witness=witness, quadrature_delta=delta)


def evaluate_logits(z, p, grid, center=0.):
    x = z - center
    if grid == "bf16":
        exponent = np.frexp(np.abs(x))[1]
        step = np.exp2(np.maximum(exponent - 8, -133))
    else:
        step = float(grid)
    units = x / step
    r = units - np.floor(units)
    lower = -r * step
    base_terms = p * np.exp(lower)
    w = base_terms * np.expm1(step)
    result = envelope(float(base_terms.sum()), w, r)
    result["variance"] = float(0.5 * np.sum(p * (1-p) * r * (1-r) * step**2))
    result["range_bound"] = float(np.max(np.where(r > 0, step, 0.))**2 / 8.)
    return result
