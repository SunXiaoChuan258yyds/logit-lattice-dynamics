"""Joint logit-box and target-contamination bounds for one probability row."""

from dataclasses import dataclass

import numpy as np


@dataclass
class JointBounds:
    lower: float
    upper: float
    error: np.ndarray
    token: int
    split: int | None


def _prefix_without_one(values):
    """Sum a positive prefix with a designated summand omitted.

    Keep the sum excluding the largest entry separately. Subtracting the
    largest would erase the entire remaining prefix on highly concentrated rows.
    """
    n = len(values)
    maximum = np.maximum.accumulate(values)
    previous_max = np.r_[0., maximum[:-1]]
    records = values > previous_max
    largest = np.r_[-1, np.maximum.accumulate(np.where(records, np.arange(n), -1))]
    total = np.r_[0., np.cumsum(values)]
    others = np.r_[0., np.cumsum(np.where(records, previous_max, values))]

    def query(end, omitted):
        return np.where(largest[end] == omitted, others[end],
                        total[end] - np.where(omitted < end, values[omitted], 0.))

    return query


def _log1pmx(x):
    answer = np.log1p(x) - x
    small = np.abs(x) < .001
    y = x[small]
    answer[small] = y*y*(-.5 + y*(1/3 + y*(-.25 + y*(.2-y/6))))
    return answer


def joint_bounds(p, t, epsilon):
    """Return a relaxation upper bound and an attainable lower bound (nats).

    p may contain numerical zeros. The result's token is the contamination
    witness for its returned vertex. The implementation uses binary64 and
    assumes radii <= 700 so that the exponential moments fit.
    """
    p, t = np.asarray(p, dtype=float), np.asarray(t, dtype=float)
    if (p.ndim != 1 or not len(p) or p.shape != t.shape
            or not np.isfinite(p).all() or np.any(p < 0)
            or abs(p.sum() - 1.) > 2e-14):
        raise ValueError("Provide one probability distribution and one radius per token.")
    if not np.isfinite(t).all() or np.any((t < 0) | (t > 700)):
        raise ValueError("Binary64 implementation requires finite radii in [0, 700].")
    if not np.isfinite(epsilon) or not 0 <= epsilon <= 1:
        raise ValueError("Contamination must be in [0, 1].")
    if len(t) == 1 or not np.any(t):
        return JointBounds(0., 0., -t.copy(), 0, None)
    alpha = 1. - epsilon
    all_high = alpha*np.sum(p*np.expm1(t)) <= epsilon
    order = np.arange(len(t)) if all_high else np.argsort(-t, kind="stable")
    s, w = t[order], p[order]
    n = len(s)
    pins = np.arange(n)
    sinh = np.sinh(s)
    small = s < .01
    ratio_minus_one = np.zeros_like(s)
    ratio_minus_one[~small] = sinh[~small] / s[~small] - 1.
    y = s[small]**2
    ratio_minus_one[small] = y*(1/6 + y*(1/120 + y*(1/5040 + y/362880)))
    neg_remainder = np.expm1(-s) + s
    v = s[small]
    neg_remainder[small] = v*v*(.5 + v*(-1/6 + v*(1/24 + v*(-1/120 + v/720))))
    exp_gain = 2*w*sinh
    mean_gain = 2*w*s
    remainder_gain = mean_gain*ratio_minus_one
    exp_prefix = _prefix_without_one(exp_gain)
    mean_prefix = _prefix_without_one(mean_gain)
    remainder_prefix = _prefix_without_one(remainder_gain)
    neg_exp_minus_one = np.dot(w, np.expm1(-s))
    neg_exp = np.dot(w, np.exp(-s))
    neg_mean = -np.sum(w*s)
    neg_h = np.dot(w, neg_remainder)

    # Virtual coordinate h skips the pin. n-1 denotes an exhausted list.
    lo = np.zeros(n, dtype=int)
    hi = np.full(n, n-1, dtype=int)
    if all_high:
        lo = hi
    else:
        while np.any(lo < hi):
            mid = (lo+hi)//2
            k = np.minimum(mid+(pins <= mid), n-1)
            end_delta = neg_exp_minus_one + exp_prefix(k+1, pins)
            crossing = alpha*end_delta >= ratio_minus_one[k] + epsilon
            active = lo < hi
            hi = np.where(active & crossing, mid, hi)
            lo = np.where(active & ~crossing, mid+1, lo)

    k = np.where(lo == n-1, n, lo+(pins <= lo))
    candidate = np.minimum(k, n-1)
    base_gain = exp_prefix(k, pins)
    base_mean = neg_mean + mean_prefix(k, pins)
    base_h = neg_h + remainder_prefix(k, pins)
    delta = neg_exp_minus_one + base_gain
    numerator = ratio_minus_one[candidate]+epsilon - alpha*delta
    denominator = alpha*exp_gain[candidate]
    # Clipping before division also handles a crossing at an unfilled vertex.
    frac = np.zeros(n)
    np.divide(np.clip(numerator, 0., denominator), denominator, out=frac,
              where=(k < n) & (denominator > 0))

    def scores(fraction):
        gain = fraction*exp_gain[candidate]
        mean = base_mean + fraction*mean_gain[candidate]
        local_delta = delta + gain
        near = np.abs(local_delta) < .25
        result = np.empty(n)
        remainder = base_h[near] + fraction[near]*remainder_gain[candidate[near]]
        result[near] = (_log1pmx(local_delta[near]) + remainder
                        + epsilon*(mean[near]+s[near]))
        result[~near] = (np.log(neg_exp + base_gain[~near] + gain[~near])
                         - alpha*mean[~near] + epsilon*s[~near])
        return result

    relaxed = scores(frac)
    best = int(np.argmax(relaxed))
    down = scores(np.zeros(n))
    up = scores((k < n).astype(float))
    witness = int(np.argmax(np.maximum(down, up)))
    filled = int(k[witness]) + int(up[witness] > down[witness])
    error = -t.copy()
    error[order[:filled]] = t[order[:filled]]
    error[order[witness]] = -s[witness]
    token = int(np.argmin(error))
    # The best adversarial token for this actual vertex can improve the bound.
    lower = max(down[witness], up[witness]) + epsilon*(-s[witness]-error[token])
    split = int(order[k[best]]) if 0 < frac[best] < 1 else None
    return JointBounds(float(lower), float(max(lower, relaxed[best])), error, token, split)
