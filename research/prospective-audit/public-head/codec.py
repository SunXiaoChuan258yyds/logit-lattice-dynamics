"""Public output matrix and audited binary16 code for teacher distributions."""
import hashlib
import math
from pathlib import Path
import struct
import sys
import numpy as np

EXPERIMENTS = Path(__file__).resolve().parents[3] / "experiments"
sys.path.insert(0, str(EXPERIMENTS))
from market_score import certified_softmax, opened_bounds
from rank_native_gguf import inspect
from verified_storage import pair_sum

HEADER = struct.Struct("<4sIII32s32s")
U = 2.0**-53
FORMAT = b"PH01"


class PublicMatrix:
    def __init__(self, path):
        self.info = inspect(path)
        self.vocab, self.width = self.info["shape"]
        dtype = {"F16": "<f2", "BF16": "<u2", "F32": "<f4"}[self.info["type"]]
        self.data = np.memmap(path, mode="r", offset=self.info["offset"],
                              dtype=dtype, shape=(self.vocab, self.width))

    def rows(self, indices):
        a = self.data[indices]
        if self.info["type"] == "BF16":
            a = (a.astype("<u4") << 16).view("<f4")
        out = a.astype(np.float64)
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite output matrix")
        return out

    def fit(self, z):
        rng = np.random.Generator(np.random.PCG64(20261207))
        ix = np.sort(rng.choice(self.vocab, min(6*self.width, self.vocab), replace=False))
        w = self.rows(ix)
        # Intercept is nuisance: additively shifting a logit row preserves softmax.
        w -= w.mean(0)
        y = z[:, ix].T.astype(float)
        y -= y.mean(0)
        fit, _, rank, _ = np.linalg.lstsq(w, y, rcond=None)
        h = fit.T.astype("<f2")
        if not np.isfinite(h).all():
            raise ValueError("Coefficient overflow")
        return h, int(rank)

    def reconstruct(self, h):
        h64 = h.astype(np.float64)
        center = np.empty((len(h), self.vocab), dtype="<f4")
        max_w = 0.
        for start in range(0, self.vocab, 2048):
            sl = slice(start, min(start+2048, self.vocab))
            w = self.rows(sl)
            max_w = max(max_w, float(np.max(np.abs(w))))
            center[:, sl] = h64 @ w.T
        if not np.isfinite(center).all():
            raise ValueError("Nonfinite centers")
        max_center = np.max(np.abs(center), axis=1).astype(float)
        l1 = np.sum(np.abs(h64), axis=1)*(1+4*self.width*U)
        # Bounds float64 products and partial sums, float32 round, underflow.
        eta = 4*(self.width+2)*U*max_w*l1 + 2.0**-23*max_center + 2.0**-125
        return center, np.nextafter(eta, np.inf)


def upward32(x):
    return np.nextafter(np.float32(x), np.float32(np.inf))


def encode(matrix, z, binding):
    if z.dtype != np.float32 or not np.isfinite(z).all() or z.shape[1] != matrix.vocab:
        raise ValueError("Teacher output must be aligned finite FP32 logits")
    h, rank = matrix.fit(z)
    center, eta = matrix.reconstruct(h)
    payload = bytearray(HEADER.pack(FORMAT,len(z),matrix.vocab,matrix.width,
                                    bytes.fromhex(matrix.info["sha256"]),bytes.fromhex(binding)))
    radii = []
    for i, row in enumerate(z):
        p, ep, _ = certified_softmax(row)
        q, eq, _ = certified_softmax(center[i])
        tv = 0.5*pair_sum(np.abs(p-q))
        upper = (tv+ep+eq+eta[i]/2)*(1+16*(2+math.ceil(math.log2(len(p))))*U)
        r = min(1., float(upward32(upper)))
        radii.append(r)
        payload.extend(h[i].tobytes()); payload.extend(struct.pack("<f",r))
    return bytes(payload), rank, radii


def decode(matrix, data, binding, expected_rows):
    magic,n,v,d,wsha,rows = HEADER.unpack_from(data)
    if (magic,v,d,wsha.hex(),rows.hex()) != (FORMAT,matrix.vocab,matrix.width,
                                             matrix.info["sha256"],binding):
        raise ValueError("Packet identity mismatch")
    if n != expected_rows or n == 0:
        raise ValueError("Packet row count differs from the registered panel")
    t = np.dtype([("h","<f2",d),("radius","<f4")])
    if len(data) != HEADER.size+n*t.itemsize:
        raise ValueError("Packet size mismatch")
    records = np.frombuffer(data, t, offset=HEADER.size)
    radius=records["radius"].astype(float)
    if not np.isfinite(records["h"]).all() or not ((radius>=0)&(radius<=1)).all():
        raise ValueError("Bad packet numerical field")
    center,eta=matrix.reconstruct(records["h"])
    return center,np.nextafter(radius+eta/2,np.inf)


def contrast_interval(softmax, r, candidate_a, candidate_b, logz_a, logz_b):
    a,b=candidate_a.astype(float),candidate_b.astype(float)
    lo,hi=opened_bounds(softmax,a,b,logz_a,logz_b)
    diff=b-a
    guard=8*U*(1+float(np.max(np.abs(a)))+float(np.max(np.abs(b))))
    width=math.nextafter(float(np.max(diff))-float(np.min(diff))+guard, math.inf)
    cost=math.nextafter(r*width, math.inf)
    return math.nextafter(lo-cost,-math.inf),math.nextafter(hi+cost,math.inf)
