"""Fixed-byte head and residual-ID sampling for later normalized KL comparisons."""
from dataclasses import dataclass
import math
import struct

import numpy as np

BUDGET = 3076
GRID = 1 << 52


def log_probs(logits):
    z = np.asarray(logits, dtype=np.float64)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite logits")
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def lattice(probabilities):
    """Close the binary64 input row to an exactly normalized 52-bit lattice."""
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 1 or not len(p) or np.any(p < 0) or not np.isfinite(p).all():
        raise ValueError("Expected one nonnegative finite probability vector")
    if abs(math.fsum(p) - 1.0) > 1e-12 or np.any(p > 1):
        raise ValueError("Probability vector must have unit mass to 1e-12")
    y = np.floor(GRID*p).astype(np.int64)
    largest = int(np.argmax(p))
    y[largest] += GRID - y.sum()
    if y[largest] < 0:
        raise ArithmeticError("Unable to close probability grid")
    return y


@dataclass(frozen=True)
class Format:
    vocab: int
    bits: int = 16
    fixed_k: int | None = None
    budget: int = BUDGET

    def __post_init__(self):
        if not 0 < self.vocab <= 2**32 or self.bits not in (16, 32):
            raise ValueError("Invalid vocabulary or mass precision")
        if not self.capacity(0) >= 1 or not 0 <= self.max_k < 65536:
            raise ValueError("Unsupported byte budget")
        if self.fixed_k is not None and not 0 <= self.fixed_k <= self.max_k:
            raise ValueError("Infeasible fixed head")

    @property
    def w(self):
        return 2 if self.vocab <= 65536 else 4

    @property
    def header(self):
        return 2 if self.fixed_k is None else 0

    @property
    def max_k(self):
        return min(self.vocab, (self.budget-self.header-self.w)//(self.w+self.bits//8))

    def capacity(self, k):
        return (self.budget-self.header-k*(self.w+self.bits//8))//self.w

    @property
    def idtype(self):
        return '<u2' if self.w == 2 else '<u4'

    @property
    def massdtype(self):
        return '<f2' if self.bits == 16 else '<f4'


def stable_top(mass, k):
    if k == 0:
        return np.array([], dtype=np.int64)
    cut = np.partition(mass, len(mass)-k)[len(mass)-k]
    hi = np.flatnonzero(mass > cut)
    tied = np.flatnonzero(mass == cut)[:k-len(hi)]
    ids = np.r_[hi, tied]
    return ids[np.lexsort((ids, -mass[ids]))]


def sample_ids(cdf, count, rng, *, stratified=False):
    total = int(cdf[-1])
    if total == 0:
        return np.zeros(count, dtype=np.int64)
    words = rng.integers(total, size=count, dtype=np.int64)
    if stratified:
        q, r = divmod(total, count)
        strata = np.arange(count, dtype=np.int64)
        if count*count + total >= 2**63:
            raise ValueError("Stratified sampling exceeds integer range")
        words = strata*q + (strata*r + words)//count
    return np.searchsorted(cdf, words, side="right")


def stratified_variances(cdf, count, mass, logits, pairs):
    """Exact-law variances by lengths of integer intersections, evaluated in FP64."""
    total = int(cdf[-1])
    if total == 0:
        return np.zeros(len(pairs))
    if total*count >= 2**63:
        raise ValueError("Stratum intersection audit exceeds integer range")
    units = np.diff(cdf, prepend=np.int64(0))
    ids = np.flatnonzero(units)
    ends = cdf[ids]*count
    edges = np.union1d(ends, np.arange(count+1, dtype=np.int64)*total)
    left = edges[:-1]
    tokens = ids[np.searchsorted(ends,left,side="right")]
    strata = left//total
    first = np.r_[0,np.flatnonzero(np.diff(strata))+1]
    weights = np.diff(edges).astype(float)/total
    z = np.asarray(logits, dtype=np.float64)
    x = z[:,tokens] - z[:1,tokens]
    means = np.add.reduceat(x*weights,first,axis=1)
    x -= means[:,strata]
    cov = (x*weights) @ x.T
    a,b = np.asarray(pairs,dtype=int).reshape(-1,2).T
    return (mass/count)**2 * np.maximum(0.,cov[a,a]+cov[b,b]-2*cov[a,b])


@dataclass
class Writer:
    fmt: Format
    grid: np.ndarray
    ids: np.ndarray
    head: np.ndarray
    cdf: np.ndarray
    residual_units: int
    draws: int

    @property
    def mass(self):
        return self.residual_units / GRID

    def encode(self, rng, *, stratified=False):
        sample = sample_ids(self.cdf,self.draws,rng,stratified=stratified)
        header = struct.pack("<H", len(self.ids)) if self.fmt.header else b""
        row = header + self.ids.tobytes() + self.head.tobytes() + sample.astype(self.fmt.idtype).tobytes()
        return row.ljust(self.fmt.budget, b"\0")

    def pair_variances(self, candidate_logits, pairs, *, stratified=False):
        """Conditional variance per pair, optionally under independent integer strata."""
        z = np.asarray(candidate_logits, dtype=np.float64)
        if z.ndim != 2 or z.shape[1] != self.fmt.vocab or not np.isfinite(z).all():
            raise ValueError("Invalid candidate logits")
        if not self.residual_units:
            return np.zeros(len(pairs))
        if stratified:
            return stratified_variances(self.cdf,self.draws,self.mass,z,pairs)
        r = np.diff(self.cdf, prepend=np.int64(0))/self.residual_units
        scale = self.mass**2 / self.draws
        centered = z-z[:1]
        centered -= (centered @ r)[:, None]
        cov = (centered*r) @ centered.T
        a, b = np.asarray(pairs, dtype=int).reshape(-1,2).T
        return scale*np.maximum(0.0, cov[a,a]+cov[b,b]-2*cov[a,b])


def prepare(probabilities, fmt, *, criterion="absolute"):
    if criterion not in ("absolute","relative"):
        raise ValueError("Unknown head selection criterion")
    y = lattice(probabilities)
    if len(y) != fmt.vocab:
        raise ValueError("Unexpected vocabulary")
    limit = fmt.max_k if fmt.fixed_k is None else fmt.fixed_k
    ids = stable_top(y, limit)
    p = y[ids]/GRID
    h = p.astype(fmt.massdtype)
    over = h.astype(float) > p
    h[over] = np.nextafter(h[over], np.array(0, dtype=fmt.massdtype))
    units = (h.astype(float)*GRID).astype(np.int64)
    if fmt.fixed_k is None:
        residual = GRID - np.r_[np.int64(0), np.cumsum(units)]
        count = fmt.capacity(np.arange(limit+1))
        # Exact integer comparisons break ties in favor of the smaller head.
        power = 2 if criterion=="absolute" else 1
        k = 0
        for j in range(1, limit+1):
            if int(residual[j])**power*int(count[k]) < int(residual[k])**power*int(count[j]):
                k = j
    else:
        k = limit
    r = y.copy()
    r[ids[:k]] -= units[:k]
    cdf = np.cumsum(r, dtype=np.int64)
    return Writer(fmt, y, ids[:k].astype(fmt.idtype), h[:k], cdf, int(cdf[-1]), int(fmt.capacity(k)))


@dataclass
class Record:
    ids: np.ndarray
    head: np.ndarray
    samples: np.ndarray
    mass: float
    vocab: int

    def expectation(self, values):
        x = np.asarray(values, dtype=np.float64)
        if x.shape[-1] != self.vocab:
            raise ValueError("Unexpected score dimension")
        return x[..., self.ids] @ self.head + self.mass*x[..., self.samples].mean(axis=-1)

    def pair_gap(self, logits_a, logits_b):
        return self.expectation(log_probs(logits_b)-log_probs(logits_a))


def decode(payload, fmt):
    if len(payload) != fmt.budget:
        raise ValueError("Incomplete or oversized row")
    k = struct.unpack_from("<H", payload)[0] if fmt.header else fmt.fixed_k
    if k > fmt.max_k:
        raise ValueError("Infeasible head")
    off = fmt.header
    ids = np.frombuffer(payload, dtype=fmt.idtype, count=k, offset=off)
    off += k*fmt.w
    h = np.frombuffer(payload, dtype=fmt.massdtype, count=k, offset=off).astype(float)
    off += k*fmt.bits//8
    sample = np.frombuffer(payload, dtype=fmt.idtype, count=fmt.capacity(k), offset=off)
    if (np.any(ids >= fmt.vocab) or np.any(sample >= fmt.vocab) or len(np.unique(ids)) != k
            or not np.isfinite(h).all() or np.any((h < 0) | (h > 1))):
        raise ValueError("Invalid coordinates or masses")
    units = h*GRID
    if np.any(units != np.floor(units)):
        raise ValueError("Head falls outside the writer grid")
    total_units = sum(map(int, units))
    if total_units > GRID:
        raise ValueError("Head exceeds unit mass")
    return Record(ids, h, sample, (GRID-total_units)/GRID, fmt.vocab)


def simultaneous_radius(weights, masses, draws, spans, comparisons, delta=0.05, tv_error=0.0, score_error=0.0):
    """Hoeffding under independent uniform IDs. spans has shape [rows, pairs].
    tv_error is a certified TV discrepancy from the target; score_error bounds
    numerical evaluation of a row's contrast. Both may be conservative scalars.
    """
    w = np.asarray(weights, dtype=float)
    t = np.asarray(masses, dtype=float)
    count = np.asarray(draws, dtype=int)
    span = np.asarray(spans, dtype=float)
    if (span.ndim != 2 or w.shape != (len(span),) or t.shape != w.shape or count.shape != w.shape
            or np.any(w < 0) or np.any((t < 0) | (t > 1)) or np.any(count < 1)
            or np.any(span < 0) or not 0 < delta < 1 or comparisons < span.shape[1]
            or comparisons < 1 or not np.isclose(w.sum(), 1, rtol=0, atol=1e-12)):
        raise ValueError("Invalid simultaneous bound inputs")
    sigma = np.sum((w[:,None]*t[:,None]*span)**2 / count[:,None], axis=0)
    tv = np.broadcast_to(np.asarray(tv_error, dtype=float), w.shape)
    eps = np.broadcast_to(np.asarray(score_error, dtype=float), span.shape)
    if np.any(tv < 0) or np.any(eps < 0):
        raise ValueError("Negative numerical allowance")
    return np.sqrt(sigma*math.log(2*comparisons/delta)/2) + (w*tv) @ span + w @ eps

