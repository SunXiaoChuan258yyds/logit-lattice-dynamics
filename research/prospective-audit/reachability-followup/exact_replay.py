"""Independent check of the four dyadic bracket points. Python 3.10+ and NumPy."""
import argparse
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
from rank_native_gguf import inspect

LO = Context(prec=90, rounding=ROUND_FLOOR)
HI = Context(prec=90, rounding=ROUND_CEILING)
C = F("17.53676509857177734375")
W_SCALE, H_SCALE, B_SCALE = 2**24, 2**44, 2**30


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Wrong input {path}")
    return path


def linf_int(matrix):
    n = matrix.shape[1]
    assert int(np.abs(matrix).max()) * n < 2**63
    return int(np.abs(matrix).sum(axis=1).max())


def exact_product(matrix, column, row_norm):
    assert row_norm * int(np.abs(column).max()) < 2**63
    return matrix @ column


def decimal_value(q):
    """All callers supply terminating dyadics. Reject any inexact conversion."""
    q = F(q)
    d = HI.divide(Decimal(q.numerator), Decimal(q.denominator))
    assert F(d) == q
    return d


def bounds_of_exp(x):
    # Decimal.exp and Decimal.ln are correctly rounded, including under directed contexts.
    # The surrounding representable numbers enclose their real values.
    e = LO.exp(x)
    return LO.next_minus(e), HI.next_plus(e)


def total_and_mean(logits, difference=None):
    lower = upper = num_lo = num_hi = Decimal(0)
    for i, z in enumerate(logits):
        e, f = bounds_of_exp(z)
        lower, upper = LO.add(lower, e), HI.add(upper, f)
        if difference is not None:
            d = difference[i]
            aa, bb = (e, f) if d >= 0 else (f, e)
            num_lo = LO.add(num_lo, LO.multiply(aa, d))
            num_hi = HI.add(num_hi, HI.multiply(bb, d))
    lz = (F(LO.next_minus(LO.ln(lower))), F(HI.next_plus(HI.ln(upper))))
    if difference is None:
        return lz
    return lz, (F(LO.divide(num_lo, upper if num_lo >= 0 else lower)),
                F(HI.divide(num_hi, lower if num_hi >= 0 else upper)))


def rounded(x, upper=False):
    k = 10**10
    n = -((-x * k).__floor__()) if upper else (x * k).__floor__()
    return format(Decimal(n).scaleb(-10), "f")


def range_out(pair):
    return [rounded(pair[0]), rounded(pair[1], True)]


def run(gguf):
    t = inspect(gguf, tensor_table=True)
    wt, gn = t["token_embd.weight"], t["output_norm.weight"]
    assert wt["sha256"] == "dbe321b43856cffd6920fc39ce1e9750556c3698aae47ca561652548d23dc2cd"
    assert gn["sha256"] == "3b87f8e27335e67fc08f159cabfd2d18f205d6c5b225a6f978153552bf01d559"
    assert wt["type"] == "F16" and wt["shape"] == (49152, 576) and gn["type"] == "F32"
    w = np.memmap(gguf, dtype="<f2", mode="r", offset=wt["offset"], shape=wt["shape"])
    # Every finite binary16 value is an integer multiple of 2^-24.
    wi = (w.astype(np.float64) * W_SCALE).astype(np.int64)
    max_row = linf_int(wi)
    g = np.memmap(gguf, dtype="<f4", mode="r", offset=gn["offset"], shape=(576,))
    scales = [abs(F(float(v))) for v in g]
    assert min(scales) > 0
    packet = checked(HERE / "observed.qeval", "d7cdd53e9f9092228b5775303ec36292fcb4056cd9040aba900fa9ec51f26030").read_bytes()
    ids = np.frombuffer(packet[:1024], "<i8")
    top = [F(float(v)) for v in np.frombuffer(packet[1024:1536], "<f4")]
    assert len(packet) == 1540 and len(set(ids)) == len(set(top)) == 128
    assert all(x > y for x, y in zip(top, top[1:]))
    mask = np.ones(len(wi), dtype=bool)
    mask[ids] = False
    A = wi[ids]
    float_A = A.astype(float) / W_SCALE
    # Floating-point linear algebra only proposes an integer matrix. All decisions use integers.
    B = np.rint((float_A.T @ np.linalg.inv(float_A @ float_A.T)) * B_SCALE).astype(np.int64)
    AB = exact_product(A, B, linf_int(A))
    scale_ab = W_SCALE * B_SCALE
    E = AB - scale_ab * np.eye(len(A), dtype=np.int64)
    drift = F(linf_int(E), scale_ab)
    assert drift < 1
    inverse_bound = F(linf_int(B), B_SCALE) / (1 - drift)
    points = np.fromfile(checked(HERE / "rms-brackets.i64", "119335df341235012808b90d26456f8d5e186973973391da7fc111c0b6b0e247"), "<i8").reshape(4, 576)
    candidate_rows = []
    for name, digest in [("bartowski", "73f2d0c6ae64fad3bd1fb2690a82a839affee932368910a0fdf5d9764ed407d2"),
                         ("mradermacher", "c5bc0bfb8613641d4dc65f79be55a69b7519be4b104cdf8c24832ee8035f4c30")]:
        raw = np.load(checked(HERE.parent / "head-conditioned" / "data" / f"lambada-1790-{name}.npy", digest), allow_pickle=False)
        assert raw.shape == (49152,) and raw.dtype == np.float32
        candidate_rows.append([Decimal.from_float(float(v)) for v in raw])
    za, zb = (total_and_mean(row) for row in candidate_rows)
    diff = [y - x for x, y in zip(*candidate_rows)]
    span = F(max(diff)) - F(min(diff))
    output = []
    for pair in (points[:2], points[2:]):
        values = []
        for point in pair:
            high, low = np.divmod(point, 2**20)
            vhi, vlo = (exact_product(wi, limb, max_row) for limb in (high, low))
            dots = [(int(a) << 20) + int(b) for a, b in zip(vhi, vlo)]
            scale_z = W_SCALE * H_SCALE
            resid = max(abs(F(dots[i], scale_z) - C - v) for i, v in zip(ids, top))
            delta = resid * inverse_bound
            eta = delta * F(max_row, W_SCALE)
            ellipsoid = sum(((F(abs(int(v)), H_SCALE) + delta) / s)**2 for v, s in zip(point, scales))
            cutoff = F(min(dots[i] for i in ids) - max(v for i, v in enumerate(dots) if mask[i]), scale_z) - 2 * eta
            assert cutoff > 0 and ellipsoid < 576
            logits = [decimal_value(F(v, scale_z)) for v in dots]
            lz, exp_d = total_and_mean(logits, diff)
            values.append((dots, eta, (lz[0] - eta - C, lz[1] + eta - C), cutoff, ellipsoid,
                           (exp_d[0] + za[0] - zb[1], exp_d[1] + za[1] - zb[0])))
        u, v = values
        assert u[2][1] < 0 < v[2][0]
        distance = F(max(abs(a-b) for a, b in zip(u[0], v[0])), scale_z) + max(u[1], v[1])
        gap = (u[5][0] - span * distance, u[5][1] + span * distance)
        output.append(dict(contrast=range_out(gap), top_separation_lower=rounded(min(u[3], v[3])),
                           ellipsoid_upper=rounded(max(u[4], v[4]), True),
                           log_partition_minus_target=[range_out(u[2]), range_out(v[2])]))
    a, b = F(output[0]["contrast"][0]), -F(output[1]["contrast"][1])
    assert a > F(1, 10000) and b > F(1, 10000)
    return dict(roots=output, deterministic_lower=rounded(min(a,b)), randomized_lower=rounded(a*b/(a+b)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--gguf", type=Path, default=ROOT.parent / "publisher-transfer/weights/smol135-teacher.gguf")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    with localcontext(HI):
        result = json.dumps(run(args.gguf), indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="ascii", newline="\n")
    print(result, end="")
