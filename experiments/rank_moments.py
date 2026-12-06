"""Reference-only moment and hidden replay packets for full-teacher risk comparisons."""
from decimal import Decimal, localcontext
from pathlib import Path
import struct

import numpy as np

UP = np.inf
DOWN = -np.inf
U = 2.0**-53


def bounds(z):
    """Enclose logsumexp and individual softmax masses of each finite row.

    All interval operations below have nonnegative operands, except adding
    the maximum back to logZ. Polynomial evaluation uses only IEEE basic ops.
    """
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or not np.isfinite(z).all() or z.shape[1] > 1_000_000:
        raise ValueError("Expected a finite batch with at most one million logits per row")
    hi_z = z.max(axis=1, keepdims=True)
    y = (hi_z-z)/256
    if np.any(y > .99999999):
        raise ValueError("This series is certified for row spans below 256")
    lo = np.ones_like(y)
    hi = np.ones_like(y)
    lo_y = np.maximum(0., np.nextafter(y, DOWN))
    hi_y = np.nextafter(y, UP)
    for j in range(18,0,-1):
        a = np.nextafter(np.nextafter(lo_y * lo, DOWN) / j, DOWN)
        b = np.nextafter(np.nextafter(hi_y * hi, UP) / j, UP)
        lo = np.nextafter(1.0 + a, DOWN)
        hi = np.nextafter(1.0 + b, UP)
    # Taylor remainder for exp on [0,1]: e/19! < 2.5e-17.
    hi = np.nextafter(hi + 2.5e-17, UP)
    lo, hi = np.nextafter(1.0/hi, DOWN), np.nextafter(1.0/lo, UP)
    for _ in range(8):
        lo, hi = np.nextafter(lo*lo, DOWN), np.nextafter(hi*hi, UP)
    safety = 2*z.shape[1]*U
    lower = np.nextafter(lo.sum(axis=1,keepdims=True)*(1-safety), DOWN)
    upper = np.nextafter(hi.sum(axis=1,keepdims=True)*(1+safety), UP)
    lp_low, lp_high = [], []
    with localcontext() as ctx:
        ctx.prec = 50
        for m,a,b in zip(hi_z[:,0],lower[:,0],upper[:,0]):
            base = Decimal.from_float(float(m))
            v = (base + Decimal.from_float(float(a)).ln().next_minus()).next_minus()
            w = (base + Decimal.from_float(float(b)).ln().next_plus()).next_plus()
            lp_low.append(np.nextafter(float(v),DOWN))
            lp_high.append(np.nextafter(float(w),UP))
    return (np.nextafter(lo/upper,DOWN), np.nextafter(hi/lower,UP),
            np.array(lp_low), np.array(lp_high))


def nominal(z):
    shifted = z-z.max(axis=-1,keepdims=True)
    e = np.exp(shifted)
    return e/e.sum(axis=-1,keepdims=True)


def up32(x):
    return np.nextafter(np.asarray(x,dtype="<f4"),np.float32(np.inf))


def serialize(values, errors):
    return b"".join(v.astype("<f2").tobytes()+struct.pack("<f",e) for v,e in zip(values, up32(errors)))


def deserialize(raw, d):
    rec = np.frombuffer(raw, dtype=np.dtype([("v","<f2",(d,)),("rad","<f4")]))
    return rec["v"].astype(float), rec["rad"].astype(float)


def point_radius(p, lo, hi):
    return np.maximum(abs(p-lo),abs(hi-p)).sum(axis=1)*(1+1e-9)+1e-15


def compile_packets(z, h, W):
    n,d = h.shape
    z = z.astype(float)
    p = nominal(z)
    lo,hi,_,_ = bounds(z)
    eps = point_radius(p,lo,hi)
    ref = p @ W
    norm_max = float(np.max(np.abs(W)))*np.sqrt(d)*(1+1e-12)
    normerr = np.linalg.norm(ref-ref.astype("<f2").astype(float),axis=1)
    # All inputs are binary floats. Bound dot-product error by gamma_V and
    # enclose every exact p inside the intervals from bounds().
    rad = (normerr + norm_max*(eps+4*W.shape[0]*U))*(1+1e-9) + 1e-13
    mbytes = serialize(ref,rad)
    hv = h.astype("<f2").astype(float)
    replay = hv @ W.T
    lq,hq,_,_ = bounds(replay)
    # Reader uses the same deterministic projection. Allow for another
    # binary64 dot implementation: ||a-b||inf <= 4d*u*||W||max*||h||1.
    rho = 4*d*U*np.max(np.abs(W))*np.abs(hv).sum(axis=1)
    tv = .5*np.maximum(np.abs(hi-lq),np.abs(hq-lo)).sum(axis=1)
    tv = (tv+np.expm1(2*rho))*(1+1e-9)+1e-13
    return mbytes, serialize(hv,tv)


def moment_gap(packet, W, hA, hB, zA, zB, logza, logzb, projA, projB, *, wmax):
    """All arguments are reader-side. Return point, lower and upper per native row."""
    d = W.shape[1]
    mu, rad = deserialize(packet,d)
    diff = hB-hA
    c = np.sum(mu*diff,axis=1)
    residual = (zB-zA)-(projB-projA)
    mn,mx = residual.min(axis=1),residual.max(axis=1)
    zloA,zhiA = logza
    zloB,zhiB = logzb
    mag = (abs(hA)+abs(hB)).sum(axis=1)
    # Conservatively cover all BLAS projections, sums, subtraction and norms.
    arithmetic = 16*d*U*(1 + (wmax + abs(mu).max(axis=1))*mag
                            + abs(zA).max(axis=1)+abs(zB).max(axis=1)
                            + abs(zloA)+abs(zhiB))
    eps = rad*np.linalg.norm(diff,axis=1)*(1+1e-12) + arithmetic
    lo = zloA-zhiB+c+mn-eps
    hi = zhiA-zloB+c+mx+eps
    return (lo+hi)/2,lo,hi
