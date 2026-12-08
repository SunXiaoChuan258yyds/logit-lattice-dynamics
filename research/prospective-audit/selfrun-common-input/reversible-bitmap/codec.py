"""Fixed-length reversible envelopes for previously emitted BMPS documents."""
import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
STUDY = HERE.parent
sys.path.insert(0, str(STUDY))
import readers as ref

HEADER = struct.Struct("<4sII32s")
TAG = {"norm": b"RVN1", "head": b"RVH1", "groups": b"RVG1"}
REL = 2.0 ** -34
TINY = 2.0 ** -690
BLOCK = 256


def zip_raw(raw):
    stream = zlib.compressobj(9, zlib.DEFLATED, -15)
    return stream.compress(raw) + stream.flush()


def unzip(raw, expected=None):
    stream = zlib.decompressobj(-15)
    value = stream.decompress(raw) + stream.flush()
    if not stream.eof or stream.unused_data or (expected is not None and len(value) != expected):
        raise ValueError("Invalid reversible compressed length")
    return value


def shape(v):
    nb = (v + 7) // 8
    k = (v + 4 - nb) // 4
    return nb, k, 4 + nb + 4*k


def shuffle(words):
    return np.frombuffer(words, "u1").reshape(-1, 4).T.copy().tobytes()


def unshuffle(planes):
    return np.frombuffer(planes, "u1").reshape(4, -1).T.copy().tobytes()


def pure_row(row, v):
    nb, k, stride = shape(v)
    if len(row) != stride:
        raise ValueError("Wrong pure row extent")
    bits = np.unpackbits(np.frombuffer(row, "u1", nb, 4), bitorder="little")
    ids = np.flatnonzero(bits[:v])
    logs = np.frombuffer(row, "<f4", k, 4 + nb)
    if len(ids) != k or np.any(bits[v:]) or not np.isfinite(logs).all():
        raise ValueError("Invalid pure support or values")
    idx = np.argsort(-logs, kind="stable")
    return ids[idx], logs[idx], struct.unpack_from("<f", row)[0], bits[:v].astype(bool)


def neighbors(values):
    ar = np.asarray(values, dtype=float)
    lo = np.maximum(0., np.nextafter(ar * (1. - REL) - TINY, -np.inf))
    hi = np.minimum(1., np.nextafter(ar * (1. + REL) + TINY, np.inf))
    return lo, hi


def interval_f32(lo, hi):
    lo32 = np.maximum(np.float32(0.), np.nextafter(lo.astype("<f4"), np.float32(-np.inf)))
    hi32 = np.minimum(np.float32(1.), np.nextafter(hi.astype("<f4"), np.float32(np.inf)))
    return np.column_stack((lo32, hi32)).astype("<f4").tobytes()


def encode_head(tail, free):
    n = len(tail)
    rank = np.argsort(-tail, kind="stable")

    def trial(k):
        selected = np.zeros(n, dtype=np.uint8)
        selected[rank[:k]] = 1
        values = tail[selected.astype(bool)].astype("<f4").tobytes()
        stream = zip_raw(np.packbits(selected, bitorder="little").tobytes() + shuffle(values))
        cap = neighbors(tail[rank[k]] if k < n else 0.)[1]
        upper = min(1., float(np.nextafter(np.float32(cap), np.float32(np.inf))))
        return struct.pack("<IIf", k, len(stream), upper) + stream

    best_k, best = 0, trial(0)
    if len(best) > free:
        return None
    trial_k = min(n, 64)
    while trial_k > best_k:
        stream = trial(trial_k)
        if len(stream) > free:
            break
        best_k, best = trial_k, stream
        trial_k = min(n, best_k * 2)
    lo, hi = best_k + 1, trial_k - 1
    while lo <= hi:
        k = (lo + hi) // 2
        stream = trial(k)
        if len(stream) <= free:
            best_k, best, lo = k, stream, k + 1
        else:
            hi = k - 1
    return best


def encode_groups(p, keep, free):
    tail = p[~keep]
    sums = np.add.reduceat(np.where(keep, 0., p), np.arange(0, len(p), BLOCK))
    lo, hi = neighbors(sums)
    # At most 256 dropped tiny terms per group plus certified arithmetic error.
    groups = interval_f32(np.maximum(0., lo - BLOCK*TINY), np.minimum(1., hi + BLOCK*TINY))
    exponent = max(-126, math.frexp(float(tail.max()))[1])
    output = bytearray(struct.pack("<h", exponent) + groups)
    if len(output) > free:
        return None
    words = np.minimum(65535., np.floor(np.ldexp(tail, 16 - exponent))).astype(np.uint16)
    for level in range(16):
        available = free - len(output)
        if not available:
            break
        count = min(len(words), 8 * available)
        bits = (words[:count] >> (15 - level)) & 1
        output.extend(np.packbits(bits.astype("u1"), bitorder="little").tobytes())
    return bytes(output)


def encode(original, teacher, kind):
    magic, n, v, identity = HEADER.unpack_from(original)
    nb, k, stride = shape(v)
    if magic != b"BMPS" or n <= 0 or not 1 < k < v or len(original) != HEADER.size+n*stride:
        raise ValueError("Unsupported input bitmap")
    if kind not in TAG:
        raise ValueError("Unknown requested reversible layout")
    if teacher.shape != (n, v) or teacher.dtype != np.dtype("<f4"):
        raise ValueError("Teacher and pure packet row shapes or precision differ")
    rows = []
    for i, z in enumerate(teacher):
        pos = HEADER.size + i*stride
        row = original[pos:pos+stride]
        compressed = zip_raw(row[:4+nb] + shuffle(row[4+nb:]))
        prefix = struct.pack("<I", len(compressed)) + compressed
        if stride - len(prefix) < 16 or not np.isfinite(z).all() or v > 2**24:
            return original
        try:
            _, _, _, keep = pure_row(row, v)
            prob, error, _ = ref.certified_softmax(z)
        except (ValueError, OverflowError, ArithmeticError):
            return original
        if not 0 <= error <= REL/4:
            return original
        peak_lo, peak_hi = neighbors(float(prob.max()))
        prefix += struct.pack("<dd", peak_lo, peak_hi)
        free = stride - len(prefix)
        if kind == "head":
            side = encode_head(prob[~keep], free)
        elif kind == "groups":
            side = encode_groups(prob, keep, free)
        else:
            side = b""
        if side is None:
            return original
        rows.append((prefix + side).ljust(stride, b"\0"))
    return HEADER.pack(TAG[kind], n, v, identity) + b"".join(rows)


def unpack_envelope(data):
    magic, n, v, identity = HEADER.unpack_from(data)
    nb, k, stride = shape(v)
    if len(data) != HEADER.size + n*stride:
        raise ValueError("Invalid charged extent")
    if magic == b"BMPS":
        return data, []
    if magic not in TAG.values():
        raise ValueError("Unknown reversible magic")
    rows, sides = [], []
    for i in range(n):
        pos = HEADER.size + i*stride
        raw = data[pos:pos+stride]
        length = struct.unpack_from("<I", raw)[0]
        if length > stride - 20:
            raise ValueError("Invalid charged row directory")
        body = unzip(raw[4:4+length], stride)
        rows.append(body[:4+nb] + unshuffle(body[4+nb:]))
        sides.append((magic, raw[4+length:], length))
    return HEADER.pack(b"BMPS", n, v, identity) + b"".join(rows), sides
