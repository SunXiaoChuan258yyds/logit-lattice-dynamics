"""Independent integer-CDF and outward native-logit checks on frozen packet witnesses."""
import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from paired_reference import PACK, from_bits, layouts, normalized, sparse_probabilities, write_row
from transfer_packets import rows_lfm, rows_qwen

G = 1 << 53


def down(x):
    return np.nextafter(x, -np.inf)


def up(x):
    return np.nextafter(x, np.inf)


def tree_sum(x, direction):
    x = np.asarray(x)
    while len(x) > 1:
        n = 2 * (len(x) // 2)
        pairs = direction(x[:n:2] + x[1:n:2])
        x = np.concatenate((pairs, x[n:]))
    return x[0]


def thresholds(f):
    assert f[-1] == 1 and np.all(f[:-1] <= f[1:]) and f[0] >= 0
    return np.ceil(np.ldexp(f, 53)).astype(np.int64)


def word_counts(v):
    if not np.any(v > 0):
        return np.zeros(len(v), dtype=np.int64)
    partial = np.cumsum(v, dtype=np.float64)
    c = thresholds(partial / partial[-1])
    return np.diff(c, prepend=np.int64(0))


def native_softmax(z):
    """Enclose exact softmax and exact log-partition without NumPy libm."""
    assert np.asarray(z).dtype == np.float32
    z = np.asarray(z, dtype=np.float64)
    m = z.max()
    gap = m - z
    assert np.all(np.isfinite(z))
    # log2 can round log2(nextafter(2**k,+inf)) back to the integer k.
    fraction, exponent = math.frexp(max(float(up(gap.max())), 1.0))
    shift = max(0, exponent - int(fraction == 0.5))
    s_lo = np.maximum(0, np.ldexp(down(gap), -shift))
    s_hi = np.ldexp(up(gap), -shift)
    assert np.all(s_hi <= 1) and shift < 135
    lower = np.ones(len(z))
    upper = lower.copy()
    for k in range(18, 0, -1):
        lower = down(1.0 + down(down(lower * s_lo) / k))
        upper = up(1.0 + up(up(upper * s_hi) / k))
    # For 0 <= s <= 1 the Lagrange remainder is at most e / 19!.
    upper = up(upper + up(3.0 / math.factorial(19)))
    lower, upper = down(1.0 / upper), up(1.0 / lower)
    for _ in range(shift):
        lower, upper = down(lower * lower), up(upper * upper)
    assert np.all(lower > 0)
    den_lo, den_hi = tree_sum(lower, down), tree_sum(upper, up)
    with localcontext() as ctx:
        ctx.prec = 60
        ln_lo = down(float(Decimal.from_float(float(den_lo)).ln().next_minus()))
        ln_hi = up(float(Decimal.from_float(float(den_hi)).ln().next_plus()))
    return down(lower / den_hi), up(upper / den_lo), down(m + ln_lo), up(m + ln_hi)


def check_synthetic():
    f = np.array([0, .5, .5, up(.5), 1.])
    counts = np.diff(thresholds(f), prepend=np.int64(0))
    assert counts.tolist() == [0, G // 2, 0, 1, G // 2 - 1]
    m = 248077 - 2
    v = np.r_[.5, np.full(m, 2.**-54), .5]
    c = word_counts(v)
    assert c[0] == c[-1] == G // 2 and not np.any(c[1:-1])
    tv = Fraction(m, (1 << 54) + m)
    assert float(tv) > 1.37e-11
    # Tiny exhaustive grid takes every original word exactly n times, even n > grid.
    grid = 32
    for n in [1, 3, 7, 16, 65]:
        words = [(k * grid + j) // n for k in range(n) for j in range(grid)]
        assert np.all(np.bincount(words, minlength=grid) == n)
    # The upper neighbor of an exact power of two needs the next scaling bin.
    for peak in (8., 16., 32., 64., 128.):
        low, high, _, _ = native_softmax(np.array([0., peak],dtype=np.float32))
        assert np.all(low <= high) and low.sum() <= 1 <= high.sum()
    x = np.array([-55., -12.1, -1., 0.222, 4.75, 7.125], dtype=np.float32)
    p_lo, p_hi, l_lo, l_hi = native_softmax(x)
    with localcontext() as ctx:
        ctx.prec = 75
        terms = [Decimal.from_float(float(z)).exp() for z in x]
        total = sum(terms)
        for lo, term, hi in zip(p_lo, terms, p_hi):
            assert Decimal.from_float(lo) < term / total < Decimal.from_float(hi)
        assert Decimal.from_float(l_lo) < total.ln() < Decimal.from_float(l_hi)
    print(f"zero/repeated CDF and stratified grid passed; lost-mass TV={float(tv):.12g}")


def tv_word_error(v):
    c = word_counts(v)
    scaled = np.ldexp(c.astype(float), -53)
    lower = down(v / tree_sum(v, up))
    upper = up(v / tree_sum(v, down))
    diff = np.maximum(np.abs(down(scaled - upper)), np.abs(up(scaled - lower)))
    min_diff = np.maximum(0, np.maximum(down(scaled - upper), down(lower - scaled)))
    return max(0.0, down(tree_sum(min_diff, down) / 2)), up(tree_sum(diff, up) / 2)


def audit_native(mode, indices):
    if mode == "lfm":
        source, cache, domain = rows_lfm, "lfm-transfer", 1
    else:
        source, cache, domain = rows_qwen, "qwen-public-transfer", 2
    archive = ROOT / "results" / ("transfer-packets-" + mode)
    total = 192 if mode == "lfm" else 640
    requested = {x if x >= 0 else total + x for x in indices}
    assert requested and min(requested) >= 0 and max(requested) < total
    for j, (meta, z, q, anchor) in enumerate(source(ROOT / "build" / cache)):
        if j not in requested:
            continue
        witness = write_row(z, meta["physical"], domain, anchor)
        for name, payload in witness.items():
            with (archive / (name + "-seed0.bin")).open("rb") as fp:
                fp.seek(j * PACK)
                assert fp.read(PACK) == payload[:PACK]
        p = np.exp(normalized(z))
        p_lo, p_hi, _, _ = native_softmax(z)
        cand_eps = []
        for qi in q[:2]:
            _, _, log_lo, log_hi = native_softmax(qi)
            qnum = normalized(qi)
            q64 = qi.astype(float)
            cand_eps.append(max(up(qnum - down(q64 - log_hi)).max(),
                                up(up(q64 - log_lo) - qnum).max()))
        for name in ["residual"] + (["anchor"] if anchor is not None else []):
            rec = layouts(len(z))[name].decode(witness[name][:PACK])[0]
            if name == "residual":
                a = sparse_probabilities(rec["ids"], from_bits(rec["loghead"]), len(z))
            else:
                a = np.exp(normalized(anchor))
            vpos = np.maximum(p - a, 0)
            vneg = np.maximum(a - p, 0)
            cpos, cneg = word_counts(vpos), word_counts(vneg)
            t = float(rec["t"])
            k = np.ldexp((cpos-cneg).astype(float), -53)
            eff_lo, eff_hi = down(a + down(t * k)), up(a + up(t * k))
            d_lo, d_hi = down(eff_lo - p_hi), up(eff_hi - p_lo)
            e1 = tree_sum(np.maximum(np.abs(d_lo), np.abs(d_hi)), up)
            e0 = max(up(1.0 - tree_sum(a, down)), up(tree_sum(a, up) - 1.0))
            result = dict(panel=mode,row=j,method=name,t=t,upper_l1_native=float(e1),
                upper_abs_mass=float(e0),pos_cdf_tv=tv_word_error(vpos),
                neg_cdf_tv=tv_word_error(vneg),candidate_log_error=cand_eps)
            print(json.dumps(result))
        if j == max(requested):
            break


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["lfm", "qwen"])
    ap.add_argument("--rows", type=int, nargs="+", default=[0])
    args = ap.parse_args()
    check_synthetic()
    if args.mode:
        audit_native(args.mode, args.rows)
