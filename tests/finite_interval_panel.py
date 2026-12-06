"""Outward-rounded replay of the smallest counted weighted-center separation."""

import argparse
import csv
from decimal import Decimal, localcontext
import gzip
import hashlib
from pathlib import Path

import numpy as np

from finite_center import Interval
from experiments.finite_center import fixed_center, probabilities


ROOT = Path(__file__).resolve().parents[1]


def absolute(x):
    return Interval(max(Decimal(0), x.lo, -x.hi), max(-x.lo, x.hi))


def replay(cache):
    with gzip.open(ROOT/"results/finite-center/rows.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    positive = [r for r in rows if float(r["mu_lo"]) - float(r["opt_hi"]) > 1e-12]
    row = min(positive, key=lambda r: float(r["mu_lo"]) - float(r["opt_hi"]))
    with np.load(cache/("rows-"+row["model"]+".npz"), allow_pickle=False) as data:
        i = list(data["docs"]).index(row["doc"])
        scores = data["scores"][i, (8,16,24,32).index(int(row["position"]))]
    if hashlib.sha256(scores.tobytes()).hexdigest() != row["row_sha"]:
        raise ValueError("Row hash mismatch")
    z = scores.astype(float)
    p = probabilities(z)
    a = float(row["opt_a"])
    u, tau = 2.**-8, 2.**-134
    b = fixed_center(p, u*np.abs(z-a)+tau).shift
    signs = np.where(fixed_center(p, u*np.abs(z-np.sum(p*z))+tau).error >= 0, 1, -1)
    # Binary64 only selects a candidate origin, affine tangent, and vertex signs.
    # Every subsequent operation encloses the exact value, including the true mean.
    with localcontext() as ctx:
        ctx.prec = 40
        I = Interval
        ca, cb = I(Decimal.from_float(a)), I(Decimal.from_float(b))
        cu, ct = I(1)/I(256), I(1)/I(2**134)
        values, inverse, counts = np.unique(z, return_inverse=True, return_counts=True)
        nplus = np.bincount(inverse[signs > 0], minlength=len(values))
        maximum = I(Decimal.from_float(float(values[-1])))
        logits = [I(Decimal.from_float(float(x))) for x in values]
        masses = [(v-maximum).exp() for v in logits]
        denom = sum((w*I(int(n)) for w,n in zip(masses,counts)), I(0))
        mean = sum((v*w*I(int(n)) for v,w,n in zip(logits,masses,counts)), I(0))/denom
        exponential, linear, upper = I(0), I(0), I(0)
        for v,w,n,pos in zip(logits,masses,counts,nplus):
            pos, n = int(pos), int(n)
            t = cu*absolute(v-mean)+ct
            exponential = exponential + w*(I(pos)*t.exp()+I(n-pos)*(-t).exp())
            linear = linear + w*I(2*pos-n)*t
            t = cu*absolute(v-ca)+ct
            x, y = cb+t, cb-t
            hx, hy = x.exp()-I(1)-x, y.exp()-I(1)-y
            upper = upper + w*I(n)*I(max(hx.lo,hy.lo), max(hx.hi,hy.hi))
        lower = (exponential/denom).log()-linear/denom
        upper = upper/denom
        gap = lower-upper
        assert gap.lo > Decimal("1.12e-12") and gap.hi < Decimal("1.14e-12")
        print(row["model"], row["position"], row["row_sha"])
        for name, x in (("weighted vertex",lower), ("candidate upper",upper), ("gap",gap)):
            print(name, x.lo, x.hi)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    replay(parser.parse_args().cache)
