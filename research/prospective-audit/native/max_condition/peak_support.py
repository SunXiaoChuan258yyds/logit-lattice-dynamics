"""Support of the union of b13032 coordinate boxes containing a physical maximum."""
import functools
import math
from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native_intervals import exp_hat, pair_sum, weight_table
from market_score import certified_softmax


@functools.lru_cache(maxsize=32)
def tables(scale, bits):
    """Outward weight boxes and a necessary band for every true maximizer."""
    if math.frexp(scale)[0] == 0.5:
        block = 1 << (16 - bits)
        word = np.arange(1 << bits, dtype=np.float64) * block
        lower = exp_hat(scale * (word - 0.5 - 1/256) - 16) * (1 - 2**-44)
        upper = exp_hat(scale * (word + block - 0.5 + 1/256) - 16) * (1 + 2**-44)
        lower[0] = 0
    else:
        lower, upper = weight_table(scale, bits)
    peak_codes = np.array([65535 - 1/64, 65535 + 1/64], dtype=np.float64)
    exponents = scale * peak_codes - 16
    peak_lo, peak_hi = exp_hat(exponents) * [1 - 2**-44, 1 + 2**-44]
    capped = np.minimum(upper, peak_hi)
    # The upper bin of every non-eligible prefix ends strictly below the
    # minimum peak. Every eligible index shares the same permitted interval.
    if np.max(capped[:-1]) > peak_lo or not lower[-1] <= peak_lo <= capped[-1]:
        raise ArithmeticError("The rounded peak band did not separate from the next code group")
    return lower, capped, peak_lo


class PeakBox:
    """Common row constraints built once, reusable across directed candidate comparisons."""

    def __init__(self, scale, high_codes, bits):
        codes = np.asarray(high_codes)
        if (codes.ndim != 1 or not 1 <= len(codes) <= 2**24 or codes.dtype.kind not in "iu"
                or not 1 <= bits <= 16 or int(codes.min()) < 0 or int(codes.max()) >= 1 << bits):
            raise ValueError("Invalid visible code array or prefix depth")
        if not math.isfinite(scale) or scale < 0 or float(np.float32(scale)) != scale:
            raise ValueError("A finite nonnegative binary32 scale is required")
        # Public callers may supply NumPy scalars. Compare and cache the decoded value in binary64.
        scale = float(scale)
        self.n = len(codes)
        self.lo = None
        if not 2**-30 <= scale <= 32/65535:
            return
        lo, hi, floor = tables(scale, bits)
        self.lo, self.hi = lo[codes], hi[codes]
        self.eligible = np.flatnonzero((codes == (1 << bits) - 1) & (self.hi >= floor))
        if not len(self.eligible) or np.any(self.lo > self.hi):
            raise ValueError("No physical maximum is compatible with the visible row")
        self.lift = np.maximum(0., floor - self.lo[self.eligible])
        self.anchor = np.maximum(floor, self.lo[self.eligible])
        self.mass_lo = math.nextafter((pair_sum(self.lo) + float(self.lift.min())) * (1 - 2**-43), 0)
        self.mass_hi = math.nextafter(pair_sum(self.hi) * (1 + 2**-43), math.inf)

    def upper(self, contrast):
        """Upper support of a normalized linear contrast, with a residual certificate."""
        d = np.asarray(contrast, dtype=np.float64)
        if d.shape != (self.n,) or not np.isfinite(d).all() or np.max(np.abs(d)) > 2**130:
            raise ValueError("Requires a finite contrast of binary32-scale magnitude")
        if self.lo is None:
            return float(d.max())
        # At a trial t the box endpoint maximizes the linear residual. Forcing
        # one eligible peak costs the least nonnegative penalty among those indices.
        t = (float(d.min()) + float(d.max())) * .5
        for _ in range(5):
            slope = d - t
            w = np.where(slope >= 0, self.hi, self.lo)
            slopes = slope[self.eligible]
            j = int(np.argmax(np.minimum(0., slopes) * self.lift))
            if slopes[j] < 0:
                w[self.eligible[j]] = self.anchor[j]
            t = float(np.sum(w * d) / np.sum(w))
        slope = d - t
        w = np.where(slope >= 0, self.hi, self.lo)
        correction = float(np.max(np.minimum(slope[self.eligible], 0.) * self.lift))
        residual = pair_sum(w * slope) + correction
        error = 2**-40 * (float(np.max(np.abs(d))) + abs(t) + 1) * self.mass_hi
        residual_hi = math.nextafter(residual + error, math.inf)
        adjust = math.nextafter(max(0., residual_hi) / self.mass_lo, math.inf)
        return min(float(d.max()), math.nextafter(t + adjust, math.inf))

    def pair(self, a, b):
        return pair_from_parts(self, *candidate_parts(a, b))


def candidate_parts(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if (a.shape != b.shape or a.ndim != 1 or not 1 <= len(a) <= 2**24 or
            any(x.dtype != np.float32 or not np.isfinite(x).all() for x in (a, b))):
        raise ValueError("Two aligned, finite binary32 candidate rows are required")
    za, zb = (certified_softmax(x)[2] for x in (a, b))
    return contrast_with_partitions(a.astype(np.float64), b.astype(np.float64), za, zb)


def contrast_with_partitions(a, b, za, zb):
    d = b - a
    error = 2**-51 * max(1., float(np.max(np.abs(d))))
    ninf, pinf = -math.inf, math.inf
    lo = math.nextafter(math.nextafter(za[0] - zb[1], ninf) - error, ninf)
    hi = math.nextafter(math.nextafter(za[1] - zb[0], pinf) + error, pinf)
    return d, (lo, hi)


def pair_from_parts(box, d, offset):
    return (math.nextafter(offset[0] - box.upper(-d), -math.inf),
            math.nextafter(offset[1] + box.upper(d), math.inf))


def certify_packed_row(row, bits, a, b):
    """Consume an original padded uint16 row or one fixed-width MSB-first prefix row."""
    if not 1 <= bits <= 16:
        raise ValueError("Expected between one and sixteen public bits")
    vocab = len(a)
    if not 1 <= vocab <= 2**24 or len(b) != vocab:
        raise ValueError("Candidate vocabulary mismatch")
    row = memoryview(row)
    payload = (2 * (vocab + vocab % 2) if bits == 16 else (vocab * bits + 7) // 8)
    if len(row) != 8 + payload:
        raise ValueError("A native row header and the exact visible payload length are required")
    scale, _ = struct.unpack_from("<ff", row)
    if bits == 16:
        high = np.frombuffer(row, dtype="<u2", count=vocab, offset=8)
    else:
        # 4096 indices is byte-aligned at every precision. Bounded temporaries
        # also support widths outside the common 4/6/8/12 menu.
        high = np.empty(vocab, dtype=np.uint16)
        shifts = np.arange(bits - 1, -1, -1, dtype=np.uint16)
        for i in range(0, vocab, 4096):
            count = min(4096, vocab - i)
            begin = 8 + i * bits // 8
            length = (count * bits + 7) // 8
            public = np.frombuffer(row[begin:begin+length], dtype=np.uint8)
            planes = np.unpackbits(public, count=count*bits).reshape(count, bits)
            high[i:i+count] = np.sum(planes.astype(np.uint16) << shifts, axis=1, dtype=np.uint16)
    return PeakBox(scale, high, bits).pair(a, b)
