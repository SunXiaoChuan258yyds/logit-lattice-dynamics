"""Fixed-price randomized traversal of a bit-sliced 4/6/8/12/16 cache."""

from fractions import Fraction
from itertools import accumulate

STAGES = (4, 6, 8, 12, 16)
BLOCK_WEIGHTS = (((4,), 2), ((2, 4), 3), ((1, 2, 3, 4), 18))


def progressive_order(documents, random, stages=STAGES):
    """Yield (document ID, old depth, new depth) for a common cumulative-price menu."""
    ids = tuple(documents)
    if len(set(ids)) != len(ids):
        raise ValueError("Document IDs must be distinct")
    stages = tuple(stages)
    increments = tuple(b - a for a, b in zip(stages, stages[1:]))
    if not increments or any(a <= 0 for a in increments):
        raise ValueError("Specify the initial depth followed by strictly increasing cumulative prices")
    if stages == STAGES:
        draw = random.randrange(23)
        for ends, weight in BLOCK_WEIGHTS:
            if draw < weight:
                break
            draw -= weight
    else:
        ends = sample_blocks(increments, random)
    first = 0
    for last in ends:
        order = list(ids)
        random.shuffle(order)
        for doc in order:
            for r in range(first + 1, last + 1):
                yield doc, stages[r - 1], stages[r]
        first = last


def verify_progressively(documents, random, reveal, certified, plane_bytes, stages=STAGES):
    """Return (passes, incremental payload bytes); callbacks own certificate state."""
    if plane_bytes <= 0:
        raise ValueError("Plane bytes must be positive and common to the documents")
    spent = 0
    if certified():
        return True, spent
    for doc, old, new in progressive_order(documents, random, stages):
        reveal(doc, old, new)
        spent += (new - old) * plane_bytes
        if certified():
            return True, spent
    return False, spent


def block_targets(prices):
    """Return the minimax coefficient and one feasible vector of expected midpoints."""
    prices = tuple(map(Fraction, prices))
    if not prices or any(a <= 0 for a in prices):
        raise ValueError("Supply a nonempty vector of positive stage prices")
    depths = tuple(accumulate(prices))
    squares = accumulate(a * a for a in prices)
    slope = max(d * d / (d * d + s) for d, s in zip(depths, squares))
    caps = [slope * d for d in depths]
    total = depths[-1] ** 2 / 2
    left = depths[-1]
    values = []
    for a, cap in zip(prices, caps):
        threshold = total / left
        if threshold <= cap:
            return slope, tuple(values + [threshold] * (len(prices) - len(values)))
        values.append(cap)
        total -= a * cap
        left -= a
    raise AssertionError("Expected a feasible threshold")


def split_midpoints(prices, values):
    """Return terminal block ends, or two boundary points and the first point's weight."""
    w = tuple(map(Fraction, prices))
    x = tuple(map(Fraction, values))
    n = len(w)
    d = tuple(accumulate(w))
    y = tuple(u - a / 2 for u, a in zip(d, w))
    slacks = tuple(accumulate(a * (h - g) for a, h, g in zip(w, x, y)))
    assert slacks[-1] == 0 and min(slacks) >= 0 and all(x[j] <= x[j + 1] for j in range(n - 1))
    ends = tuple(j + 1 for j, gap in enumerate(slacks) if gap == 0)
    start = 0
    for end in ends:
        change = next((j for j in range(start + 1, end) if x[j] != x[start]), end)
        if change != end:
            break
        start = end
    else:
        return ends, None
    next_change = next((j for j in range(change + 1, end) if x[j] != x[change]), end)
    e = [Fraction(0)] * n
    e[start:change] = [Fraction(1)] * (change - start)
    e[change:next_change] = [-sum(w[start:change]) / sum(w[change:next_change])] * (next_change - change)
    slopes = tuple(accumulate(a * b for a, b in zip(w, e)))
    limits = list(zip(slacks[:-1], slopes[:-1]))
    limits.extend((x[j + 1] - x[j], e[j + 1] - e[j]) for j in range(n - 1))
    plus = min(v / (-t) for v, t in limits if t < 0)
    minus = min(v / t for v, t in limits if t > 0)
    assert min(plus, minus) > 0
    xp = tuple(h + plus * b for h, b in zip(x, e))
    xm = tuple(h - minus * b for h, b in zip(x, e))
    return None, (xp, xm, minus / (plus + minus))


def sample_blocks(prices, random):
    """Sample optimal contiguous blocks for a common, positive rational price menu."""
    prices = tuple(map(Fraction, prices))
    _, values = block_targets(prices)
    for _ in prices:
        ends, split = split_midpoints(prices, values)
        if ends is not None:
            return ends
        xp, xm, p = split
        values = xp if random.randrange(p.denominator) < p.numerator else xm
    raise AssertionError("Rounding did not reach a vertex")
