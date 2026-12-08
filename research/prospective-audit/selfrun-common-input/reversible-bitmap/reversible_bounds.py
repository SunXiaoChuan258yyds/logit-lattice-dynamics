"""Normalized probability enclosures and outward contrast bounds from paid bytes only."""
import math
import struct
import sys

from codec import BLOCK, REL, TINY, STUDY, TAG, np, pure_row, unzip, unshuffle

sys.path.insert(0, str(STUDY / "census/qeval-certificate"))
from qeval_bounds import physical, prepare_pair
from verified_storage import pair_sum


class Supplemental:
    def __init__(self, row, side, v):
        ids, logs, tail, keep = pure_row(row, v)
        base = physical(ids, logs, tail, v, "offset")
        tag, fields, compressed = side
        peak_lo, peak_hi = struct.unpack_from("<dd", fields)
        if not 0 < peak_lo <= peak_hi <= 1:
            raise ValueError("Invalid peak probability")
        self.low = np.maximum(0., np.nextafter(base.lower * peak_lo, -np.inf))
        self.high = np.minimum(1., np.nextafter(base.upper * peak_hi, np.inf))
        self.labels = np.zeros(v, dtype=int)
        self.mass_low, self.mass_high = np.array([1.]), np.array([1.])
        self.info = {"compressed_pure_row": compressed, "extra_head": 0, "tail_full_planes": 0}
        rest = fields[16:]
        if tag == TAG["head"]:
            k, size, cap = struct.unpack_from("<IIf", rest)
            t = v - len(ids)
            mask_len = (t + 7) // 8
            stream = unzip(rest[12:12+size], mask_len + 4*k)
            bits = np.unpackbits(np.frombuffer(stream[:mask_len], "u1"), bitorder="little")
            if np.any(bits[t:]) or int(bits.sum()) != k or not 0 <= cap <= 1:
                raise ValueError("Invalid purchased head")
            tail_ids = np.flatnonzero(~keep)
            selected = bits[:t].astype(bool)
            values = np.frombuffer(unshuffle(stream[mask_len:]), "<f4").astype(float)
            # FP32 rounding including subnormals, then certified softmax approximation.
            lower = np.maximum(0., np.nextafter(values*(1.-2**-22)-2**-147, -np.inf))
            upper = np.minimum(1., np.nextafter(values*(1.+2**-22)+2**-147, np.inf))
            extra = tail_ids[selected]
            self.low[extra] = np.maximum(self.low[extra], lower)
            self.high[extra] = np.minimum(self.high[extra], upper)
            remaining = tail_ids[~selected]
            self.high[remaining] = np.minimum(self.high[remaining], cap)
            self.info["extra_head"] = k
        elif tag == TAG["groups"]:
            g = (v + BLOCK - 1) // BLOCK
            exponent = struct.unpack_from("<h", rest)[0]
            masses = np.frombuffer(rest, "<f4", 2*g, 2).reshape(g,2).astype(float)
            if not np.all((0 <= masses[:,0]) & (masses[:,0] <= masses[:,1]) & (masses[:,1] <= 1)):
                raise ValueError("Invalid group mass interval")
            sidebits = rest[2+8*g:]
            t = v - len(ids)
            levels = np.zeros(t, dtype=int)
            codes = np.zeros(t, dtype=int)
            used = 0
            for depth in range(16):
                count = min(t, 8*(len(sidebits)-used))
                if count == 0:
                    break
                nbytes = (count+7)//8
                bits = np.unpackbits(np.frombuffer(sidebits, "u1", nbytes, used), bitorder="little")
                codes[:count] = codes[:count]*2 + bits[:count]
                levels[:count] += 1
                used += nbytes
            steps = np.ldexp(np.ones(t), exponent-levels)
            lower = np.maximum(0., np.nextafter(codes*steps*(1.-REL)-TINY, -np.inf))
            upper = np.minimum(1., np.nextafter((codes+1)*steps*(1.+REL)+TINY, np.inf))
            self.low[~keep] = np.maximum(self.low[~keep], lower)
            self.high[~keep] = np.minimum(self.high[~keep], upper)
            self.labels[~keep] = 1 + np.flatnonzero(~keep)//BLOCK
            # 2^-40 exceeds 24 stages of binary64 pairwise sum including the subtraction.
            tail_lo, tail_hi = pair_sum(masses[:,0]), pair_sum(masses[:,1])
            self.mass_low = np.r_[max(0., 1-tail_hi-2**-40*max(1.,tail_hi)), masses[:,0]]
            self.mass_high = np.r_[min(1., 1-tail_lo+2**-40*max(1.,tail_lo)), masses[:,1]]
            self.info["tail_full_planes"] = int(levels.min())
            self.info["tokens_at_next_plane"] = int(np.sum(levels > levels.min()))
        elif tag != TAG["norm"]:
            raise ValueError("Unexpected extension")
        if np.any(self.low > self.high) or np.any(self.mass_low > self.mass_high):
            raise ValueError("Inconsistent paid intervals")

    def support(self, d):
        # Choose dual multipliers numerically. Validity only uses the final residual.
        labels = self.labels
        found = np.unique(labels)
        local = np.searchsorted(found, labels)
        low_mass, high_mass = self.mass_low[found], self.mass_high[found]
        cap = self.high - self.low
        lower = np.bincount(local, weights=self.low, minlength=len(found))
        positive = lower + np.bincount(local, weights=np.where(d>0, cap, 0.), minlength=len(found))
        wanted = np.where(positive >= high_mass, high_mass, low_mass) - lower
        order = np.lexsort((-d, local))
        seq = local[order]
        starts = np.r_[0, 1+np.flatnonzero(seq[1:] != seq[:-1])]
        ends = np.r_[starts[1:],len(seq)]-1
        sums = np.r_[0.,np.cumsum(cap[order])]
        within = sums[1:] - sums[starts][seq]
        hit = np.where(within >= wanted[seq], np.arange(len(d)), len(d))
        first = np.minimum(np.minimum.reduceat(hit, starts), ends)
        mu = np.where((positive >= low_mass) & (positive <= high_mass), 0., d[order[first]])
        delta = d-mu[local]
        rest = pair_sum(np.where(delta >= 0, self.high, self.low)*delta)
        total = pair_sum(mu*np.where(mu >= 0, high_mass, low_mass)) + rest
        size = max(1.,float(np.max(np.abs(d))))
        error = 2**-34 * size * (1. + pair_sum(self.high) + pair_sum(high_mass))
        return min(float(np.max(d)), math.nextafter(total+error, math.inf))

    def pair(self, c):
        lo, hi = -self.support(-c.d), self.support(c.d)
        return [math.nextafter(c.offset[0]+lo,-math.inf),
                math.nextafter(c.offset[1]+hi, math.inf)]
