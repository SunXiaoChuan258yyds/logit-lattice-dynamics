"""Read b13032 native cache rows and pack a refinement made of their high bits."""
import functools
import math
import struct
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/'experiments/verified_storage.py').is_file())
sys.path.insert(0, str(ROOT/'experiments'))
from verified_storage import exp_hat, pair_sum
from market_score import certified_softmax

WIDTHS = (4, 6, 8, 12, 16)
HEADER = struct.Struct('<8sIii')
PREFIX_MAGIC = b'LCP1'


def read_native(data):
    magic, ctx, vocab, chunks = HEADER.unpack_from(data)
    if magic != b'_logits_' or not 2 <= ctx <= 2**24 or not 2 <= vocab <= 2**24 or chunks < 1:
        raise ValueError('Unsupported b13032 header')
    start = HEADER.size + 4*ctx*chunks
    rows = (ctx-1-ctx//2)*chunks
    stride = 8 + 2*(vocab + vocab%2)
    if len(data) != start+rows*stride:
        raise ValueError('Misaligned native payload or trailing bytes')
    return start, rows, vocab, stride


def encode_source_row(z):
    if z.dtype != np.float32 or not np.isfinite(z).all():
        raise ValueError('Finite FP32 logits required')
    peak = z.max()
    floor = max(z.min(), peak-np.float32(16))
    scale = (peak-floor)/np.float32(65535)
    # This header field is diagnostic; the certificate ignores its transcendental reduction.
    minimum = (floor-peak) - np.float32(np.log(np.exp(z-peak).sum(dtype=np.float64)))
    codes = np.zeros(len(z) + len(z)%2, dtype='<u2')
    if scale:
        intcode = np.rint(np.maximum(z-floor, np.float32(0))*(np.float32(1)/scale))
        if intcode.max() > 65535:
            raise ArithmeticError('16-bit cast would wrap')
        codes[:len(z)] = intcode
    return struct.pack('<ff', scale, minimum) + codes.tobytes()


def prefix(row, vocab, bits):
    if bits == 16:
        return row
    words = np.frombuffer(row, '<u2', count=vocab, offset=8)
    # Row-major, token-major, MSB first. Group four codes for six bits, two for twelve.
    per = 8//math.gcd(8,bits)
    pad = (-vocab)%per
    high = np.pad((words>>(16-bits)).astype(np.uint32), (0,pad)).reshape(-1,per)
    out = np.zeros(len(high), dtype=np.uint32)
    for col in range(per):
        out = (out<<bits) | high[:,col]
    nbytes = bits*per//8
    packed = np.column_stack([(out>>(8*j)).astype('u1') for j in reversed(range(nbytes))])
    return row[:8]+packed.tobytes()[:(vocab*bits+7)//8]


def unpack(row, vocab, bits):
    scale, minimum = struct.unpack_from('<ff', row)
    if bits == 16:
        return scale, minimum, np.frombuffer(row, '<u2', count=vocab, offset=8)
    per = 8//math.gcd(8,bits)
    nbytes = per*bits//8
    raw = np.frombuffer(row, 'u1', offset=8)
    if len(raw)!=(vocab*bits+7)//8:
        raise ValueError('Prefix length mismatch')
    padded = np.pad(raw,(0,(-len(raw))%nbytes)).reshape(-1,nbytes)
    wide = np.zeros(len(padded), dtype=np.uint32)
    for col in range(nbytes):
        wide=(wide<<8)|padded[:,col]
    mask = (1<<bits)-1
    return scale, minimum, np.column_stack([(wide>>(j*bits))&mask for j in reversed(range(per))]).ravel()[:vocab]


@functools.lru_cache(maxsize=32)
def weight_table(scale, bits):
    if not 2**-30 <= scale <= 32/65535:
        raise ValueError('Degenerate or unsupported native scale; abstain')
    # A nonzero pre-round y differs from exact (z_i-floor)/scale by < 1/32
    # native code unit under the IEEE contract in NATIVE-CACHE.md.
    high = np.arange(1<<bits, dtype=np.float64)
    block = 1 << (16-bits)
    tlo = scale*(high*block - .5 - 1/32)
    thi = scale*((high+1)*block - .5 + 1/32)
    # All centers and endpoints are dyadics fitting exactly in binary64.
    lo = exp_hat(tlo-16)*(1.-2**-44)
    hi = exp_hat(thi-16)*(1.+2**-44)
    lo[0] = 0.
    return lo, hi


def weights(row, vocab, bits):
    scale, _, words = unpack(row,vocab,bits)
    lo, hi = weight_table(scale,bits)
    return lo[words], hi[words]


def extreme(d, lo, hi, largest):
    # Iterates select a support point. Only the final residual bound is evidentiary.
    if largest:
        def choose(x): return np.where(d>=x,hi,lo)
    else:
        def choose(x): return np.where(d>=x,lo,hi)
    x=0.
    for _ in range(4):
        w=choose(x)
        x=float(np.sum(d*w)/np.sum(w))
    w=choose(x)
    f=pair_sum(w*(d-x))
    lower_mass=pair_sum(lo)*(1.-2**-43)
    upper_mass=pair_sum(hi)*(1.+2**-43)
    if lower_mass<=0 or not math.isfinite(x):
        return float(np.max(d) if largest else np.min(d))
    # Finite FP32 contrasts from tested inputs satisfy |a|,|b|<=4096.
    # Reduction of at most 2^24 entries has at most 24 additions per path.
    eps=2**-41*(max(abs(float(np.min(d))),abs(float(np.max(d))))+abs(x)+1)*upper_mass
    toward = math.inf if largest else -math.inf
    def outer(value): return math.nextafter(value,toward)
    residual = max(0.,outer(f+eps)) if largest else min(0.,outer(f-eps))
    return outer(outer(x+outer(residual/lower_mass))+(2**-38 if largest else -2**-38))


def candidate_contrast(a,b):
    if not all(z.dtype==np.float32 and np.isfinite(z).all() and np.max(np.abs(z))<=4096 for z in (a,b)):
        raise ValueError('Unsupported candidate')
    za=certified_softmax(a)[2]
    zb=certified_softmax(b)[2]
    raw=b.astype(float)-a.astype(float)
    # Errors of binary64 b-a and separate partition subtractions, at these magnitudes.
    return raw,(za[0]-zb[1]-2**-36,za[1]-zb[0]+2**-36)


def bound(d, offset, lo, hi):
    return (math.nextafter(extreme(d,lo,hi,False)+offset[0],-math.inf),
            math.nextafter(extreme(d,lo,hi,True)+offset[1],math.inf))


def pack_file(raw, bits):
    start,rows,vocab,stride=read_native(raw)
    if bits==16:
        return raw
    # Native file header and IDs retained verbatim after the five-byte wrapper.
    out=bytearray(PREFIX_MAGIC+bytes([bits])+raw[:start])
    for i in range(rows):
        pos=start+i*stride
        out.extend(prefix(raw[pos:pos+stride],vocab,bits))
    return bytes(out)
