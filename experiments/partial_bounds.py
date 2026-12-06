"""Order U4 reads from public inputs and certify actual prefixes of each order."""

import numpy as np

ORDERS = ("weighted", "mass", "index", "random", "expected")
BUDGETS = (0.01, 0.002, 0.03)


def groups(v, k):
    return np.pad(v, (0, (-k) % 64)).reshape(-1, 64)


def h(t):
    return np.expm1(t) - t


def sinhc(t):
    out = np.ones_like(t)
    np.divide(np.sinh(t), t, out=out, where=t != 0)
    return out


def public_info(p, centered, block, lo, scale):
    """The caller supplies clean input and grid metadata, with no cache codes."""
    k = len(p)
    weights = groups(p, k)
    z = np.pad(centered, (0, (-k) % 64), mode="edge").reshape(-1, 64)
    sub = np.abs(block - z)
    minima = block == lo[:, None]
    radii = np.where(minima, 0.0, scale.astype(float)[:, None] / 2) + sub
    mass = weights.sum(axis=1)
    weight_min = np.sum(weights * minima, axis=1)
    bin_p = np.stack((weight_min, np.sum(weights * (~minima), axis=1)), axis=1)
    bin_t = np.stack(
        (np.where(minima, radii, 0.0).max(axis=1), np.where(~minima, radii, 0.0).max(axis=1)), axis=1
    )
    ratio = sinhc(bin_t)
    order = np.argsort(np.log(ratio).ravel(), kind="stable")
    cutoff = np.log(ratio).ravel()[order]
    pt = bin_p * bin_t
    ps = bin_p * np.sinh(bin_t)

    def suffix(values):
        return np.append(np.cumsum(values.ravel()[order][::-1])[::-1], 0.0)

    g = len(mass)

    def desc(values):
        return np.argsort(-values, kind="stable")

    orders = [
        desc((weights * (1 - weights) * radii**2).sum(axis=1)),
        desc(mass),
        np.arange(g),
        np.random.default_rng(20261207).permutation(g),
        desc((weights * (h(radii) - sinhc(radii) + 1)).sum(axis=1)),
    ]
    exact_zero = (weights * h(radii)).sum(axis=1)
    return dict(
        k=k,
        g=g,
        weights=weights,
        centered=z,
        mass=mass,
        orders=orders,
        exact_zero=exact_zero,
        bin_t=bin_t,
        bin_p=bin_p,
        pt=pt,
        ps=ps,
        mminus=(bin_p * np.expm1(-bin_t)).sum(axis=1),
        log_ratio=np.log(ratio),
        cutoff=cutoff,
        suffix_t=suffix(pt),
        suffix_s=suffix(ps),
        lo=lo,
        scale=scale,
    )


def read_codes(packed, index, info):
    """Read only the selected physical code bytes. All upstream information is public."""
    raw = packed[index]
    lo = info["lo"][index].astype(float)
    sc = info["scale"][index].astype(float)
    codes = np.stack((raw & 15, raw >> 4), axis=-1).reshape(len(index), 64)
    errors = lo[:, None] + sc[:, None] * codes - info["centered"][index]
    p = info["weights"][index]
    return (
        np.sum(p * errors, axis=1),
        np.sum(p * np.expm1(errors), axis=1),
        np.sum(p * h(errors), axis=1),
    )


def prefix_bounds(info, packed, order):
    """Return the nested enclosure after each actual block read up to floor(G/4).

    For a given c the positive-radius endpoint is active iff log(sinh(t)/t)>=c.
    Sorted suffix sums give that part of the FULL support; subtract previously read
    cells. The independent check directly evaluates the two endpoint remainders.
    """
    cap = info["g"] // 4
    index = order[:cap]
    md, me, observed_h = read_codes(packed, index, info)
    s = np.cumsum(info["mass"][index])
    c = np.log1p(np.cumsum(me) / s)
    lower = s * c - np.cumsum(md)
    zero = info["exact_zero"].sum()
    at_zero = zero + np.cumsum(observed_h - info["exact_zero"][index])
    threshold = np.searchsorted(info["cutoff"], c, side="left")
    included = np.arange(cap)[None, :] <= np.arange(cap)[:, None]
    plus = included[:, :, None] & (info["log_ratio"][index][None, :, :] >= c[:, None, None])
    sum_s = info["suffix_s"][threshold] - np.sum(plus * info["ps"][index][None, :, :], axis=(1, 2))
    sum_t = info["suffix_t"][threshold] - np.sum(plus * info["pt"][index][None, :, :], axis=(1, 2))
    remain_m = info["mminus"].sum() - np.cumsum(info["mminus"][index])
    remain_t = info["pt"].sum() - np.cumsum(info["pt"][index].sum(axis=1))
    upper = lower + (1 - s) * h(-c) + np.exp(-c) * (remain_m + 2 * sum_s) + remain_t - 2 * sum_t
    lower = np.maximum.accumulate(np.r_[0.0, lower])
    upper = np.minimum.accumulate(np.r_[zero, np.minimum(at_zero, upper)])
    return index, lower, upper


def decisions(lower, upper, budget):
    accept = upper + np.where(upper > 0, 1e-10, 0.0) <= budget
    reject = lower > budget + 1e-10
    decided = np.flatnonzero(accept | reject)
    if not len(decided):
        return len(lower) - 1, "unresolved"
    k = int(decided[0])
    return k, "accept" if accept[k] else "reject"


def sequential_primary(info, read_one, budget):
    """Independent scalar read loop; the supplied block accessor is the only code access."""
    lo, hi = 0.0, info["exact_zero"].sum()
    s = md = me = oh = 0.0
    p = info["bin_p"].copy()
    t = info["bin_t"]
    zero = hi
    for count in range(info["g"] // 4 + 1):
        if hi + (1e-10 if hi > 0 else 0.0) <= budget:
            return count, "accept", lo, hi
        if lo > budget + 1e-10:
            return count, "reject", lo, hi
        if count == info["g"] // 4:
            return count, "unresolved", lo, hi
        ix = int(info["orders"][0][count])
        d, e, v = read_one(ix)
        s += info["mass"][ix]
        md += d
        me += e
        oh += v
        c = np.log1p(me / s)
        known = s * c - md
        p[ix, :] = 0.0
        zero -= info["exact_zero"][ix]
        lo = max(lo, known)
        hi = min(hi, zero + oh, known + np.sum(p * np.maximum(h(t - c), h(-t - c))))
