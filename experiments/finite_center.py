"""Finite-precision box risk for a stored logit row (all losses in nats)."""

from dataclasses import dataclass
from math import ceil, log1p

import numpy as np


def probabilities(z):
    z = np.asarray(z, dtype=np.float64)
    weights = np.exp(z - z.max())
    return weights / weights.sum()


def exponential_remainder(x):
    """exp(x)-1-x with relative accuracy at zero."""
    x = np.asarray(x)
    small = np.abs(x) < 0.001
    answer = np.expm1(x) - x
    v = x[small]
    answer[small] = v * v * (0.5 + v * (1/6 + v * (1/24 + v/120)))
    return answer


def divergence(p, error):
    centered = error - np.sum(p * error)
    return log1p(np.sum(p * exponential_remainder(centered)))


@dataclass
class Bounds:
    lower: float
    upper: float
    shift: float
    error: np.ndarray
    split: int | None


def fixed_center(p, t):
    """A relaxed upper bound and a vertex lower bound. Inputs must fit exp(t)."""
    p, t = np.asarray(p, dtype=float), np.asarray(t, dtype=float)
    if p.ndim != 1 or p.shape != t.shape or np.any(t < 0) or not len(t):
        raise ValueError("Provide one nonnegative radius per probability.")
    if not np.isclose(p.sum(), 1, atol=2e-14, rtol=0) or np.any(p < 0):
        raise ValueError("Probabilities must be nonnegative and sum to one.")
    # Walk the upper boundary of the relaxed set of (mean, exponential moment).
    order = np.argsort(-t, kind="stable")
    s = t[order]
    increments = 2 * p[order] * np.sinh(s)
    base = np.sum(p * np.expm1(-t))
    ends = base + np.cumsum(increments)
    thresholds = np.zeros_like(s)
    regular = s >= 0.001
    thresholds[regular] = np.sinh(s[regular]) / s[regular] - 1
    y = s[~regular] ** 2
    thresholds[~regular] = y * (1/6 + y * (1/120 + y/5040))
    crossings = np.flatnonzero(ends >= thresholds)
    k = int(crossings[0]) if len(crossings) else len(t)
    low = -t.copy()
    low[order[:k]] *= -1
    delta = np.sum(p * np.expm1(low))
    high = low.copy()
    split = None
    if k < len(t):
        j = int(order[k])
        high[j] = t[j]
        if delta < thresholds[k] < delta + increments[k]:
            split = j
        delta = np.clip(thresholds[k], delta, delta + increments[k])
    b = -log1p(delta)
    upper = np.sum(p * np.maximum(exponential_remainder(b+t),
                                  exponential_remainder(b-t)))
    lower, error = max(((divergence(p, e), e) for e in (low, high)),
                       key=lambda pair: pair[0])
    return Bounds(lower, float(upper), b, error, split)


def universal_lower(z, p, u):
    return max(divergence(p, u*z), divergence(p, -u*z))


def range_upper(t):
    """Sharp distribution-free bound from the two largest box radii."""
    if len(t) < 2:
        return 0.
    d = np.sum(np.partition(t, -2)[-2:])
    if d == 0:
        return 0.
    # For small spans the series avoids cancellation in two first-order terms.
    if d < .001:
        return float(d*d*(1/8 + d*d*(-1/576 + d*d/25920)))
    if d > 1:
        frac = -np.expm1(-d)
        return float(d+np.log(frac)-np.log(d)-1+d*np.exp(-d)/frac)
    width = np.expm1(d)
    return float(np.log(width/d) - 1 + d/width)


def dual_lower(z, p, error, u, tau):
    """One feasible tilted distribution, minimized over all origins."""
    m = np.max(error)
    weights = p * np.exp(error - m)
    q = weights / weights.sum()
    d = np.abs(q - p)
    if not d.sum():
        return 0.
    order = np.argsort(z)
    med = z[order[np.searchsorted(np.cumsum(d[order]), d.sum()/2)]]
    # KL(q||p) = (q-p).error - D_p(error).
    penalty = np.sum((q-p)*error) - divergence(p, error)
    return float(np.sum(d*(u*np.abs(z-med)+tau)) - penalty)


def optimize_center(z, u, tau=0., iterations=36):
    """Minimize the relaxed upper bound and bracket the true global optimum."""
    z = np.asarray(z, dtype=float)
    if u < 0 or tau < 0 or not np.all(np.isfinite(z)) or not len(z):
        raise ValueError("Finite logits and nonnegative error parameters are required.")
    p = probabilities(z)
    def evaluate(a):
        return fixed_center(p, u*np.abs(z-a)+tau)
    left, right = float(z.min()), float(z.max())
    ratio = (5**0.5-1)/2
    x, y = right-ratio*(right-left), left+ratio*(right-left)
    fx, fy = evaluate(x), evaluate(y)
    for _ in range(iterations):
        if fx.upper <= fy.upper:
            right, y, fy = y, x, fx
            x = right-ratio*(right-left)
            fx = evaluate(x)
        else:
            left, x, fx = x, y, fy
            y = left+ratio*(right-left)
            fy = evaluate(y)
    mu = float(np.sum(p*z))
    a, bounds = min(((x, fx), (y, fy), (mu, evaluate(mu))),
                    key=lambda pair: pair[1].upper)
    lower = max(universal_lower(z, p, u), dual_lower(z, p, bounds.error, u, tau))
    return a, lower, bounds


def rounded_cost_bounds(p, t, tolerance, max_states=None):
    """Additive-error DP at one origin, with O(K sum_i p_i t_i/tolerance) states."""
    p, t = np.asarray(p, dtype=float), np.asarray(t, dtype=float)
    if tolerance <= 0:
        raise ValueError("Tolerance must be positive.")
    item_costs = 2*p*t
    h = tolerance / len(t)
    costs = [int(np.floor(c/h)) for c in item_costs]
    n = sum(costs)+1
    if max_states is not None and n > max_states:
        raise ValueError(f"The requested tolerance needs {n} cost states.")
    value = np.full(n, -np.inf)
    value[0] = 0.
    last = 0
    for c, gain in zip(costs, 2*p*np.sinh(t)):
        # The temporary RHS preserves 0/1 choices, including items of cost zero.
        dest = value[c:c+last+1]
        np.maximum(dest, value[:last+1] + gain, out=dest)
        last += c
    indices = np.flatnonzero(np.isfinite(value))
    base = np.sum(p*np.exp(-t))
    upper = np.max(np.log(base+value[indices]) + np.sum(p*t) - h*indices)
    return float(upper - tolerance), float(upper)


def certified_grid(z, u, tau, tolerance):
    """Uniform additive guarantee in real arithmetic, for small difficult rows."""
    z = np.asarray(z, dtype=float)
    p = probabilities(z)
    count = max(1, ceil(2*u*np.ptp(z)/tolerance))
    centers = np.linspace(z.min(), z.max(), count+1)
    brackets = [rounded_cost_bounds(p, u*np.abs(z-a)+tau, tolerance/2)
                for a in centers]
    j = min(range(len(centers)), key=lambda k: brackets[k][1])
    mesh_error = u*np.ptp(z)/count
    return centers[j], min(l for l, _ in brackets)-mesh_error, brackets[j][1]
