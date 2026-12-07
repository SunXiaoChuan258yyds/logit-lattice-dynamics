"""Exhaust synthetic finite cases. Requires Python 3.10+ and no external packages."""

from fractions import Fraction
from itertools import combinations, product
from math import comb, exp, fsum, log, sqrt, tanh

TOL = 2e-12


def normalize(values):
    total = fsum(values)
    return tuple(x / total for x in values)


def osc(values):
    return max(values) - min(values) if values else 0.0


def dot(xs, ys):
    return fsum(x * y for x, y in zip(xs, ys, strict=True))


def positive_compositions(total, size):
    for cuts in combinations(range(1, total), size - 1):
        boundaries = (0, *cuts, total)
        yield tuple(b - a for a, b in zip(boundaries[:-1], boundaries[1:]))


def capped(weights, mass, cap):
    """Active-set implementation in unnormalized positive weights."""
    if not weights:
        return ()
    if mass == 0:
        return (0.0,) * len(weights)
    assert mass <= len(weights) * cap + TOL
    out = [0.0] * len(weights)
    free = list(range(len(weights)))
    remaining = mass
    while free:
        scale = remaining / fsum(weights[i] for i in free)
        saturated = [i for i in free if scale * weights[i] > cap]
        if not saturated:
            for i in free:
                out[i] = scale * weights[i]
            break
        for i in saturated:
            out[i] = cap
            remaining -= cap
        free = [i for i in free if i not in saturated]
    assert abs(fsum(out) - mass) < TOL
    return tuple(out)


def packet(probs, k, h, weights):
    head = sorted(range(len(probs)), key=lambda i: (-probs[i], i))[:k]
    tail = tuple(i for i in range(len(probs)) if i not in head)
    floors = [probs[i] if h == 0 else (probs[i] // h) * h for i in head]
    delta = sum(probs[i] - val for i, val in zip(head, floors))
    remaining = 1 - sum(floors)
    out = [0.0] * len(probs)
    for i, val in zip(head, floors):
        out[i] = float(val)
    if not tail:
        for i in head:
            out[i] += float(delta / k)
        return tuple(out), tail, delta, False
    cap = min(floors) + h if head else 1
    fallback = remaining > cap * len(tail)
    cap = max(cap, remaining / len(tail))
    filled = capped([weights[i] for i in tail], float(remaining), float(cap))
    for i, val in zip(tail, filled):
        out[i] = val
    return tuple(out), tail, delta, fallback


def check_packet_grid():
    comparisons = fallbacks = 0
    directions = tuple(product((0.0, 1.0), repeat=4))
    for integers in positive_compositions(12, 4):
        p = tuple(Fraction(x, 12) for x in integers)
        for k, h, w in product(
            range(5),
            (Fraction(0), Fraction(1, 12), Fraction(1, 7), Fraction(1, 4)),
            ((1, 1, 1, 1), (7, 2, 5, 1), (1, 3, 8, 20), (20, 8, 3, 1)),
        ):
            model, tail, delta, fallback = packet(p, k, h, w)
            fallbacks += fallback
            assert abs(fsum(model) - 1.0) < TOL
            true_tail = float(sum(p[i] for i in tail))
            latent = osc(tuple(log(w[i] / float(p[i])) for i in tail))
            for d in directions:
                discrepancy = abs(dot(model, d) - dot(p, d))
                radius = true_tail * osc(tuple(d[i] for i in tail)) * tanh(latent / 4)
                radius += float(delta) * osc(d)
                assert discrepancy <= radius + TOL, (p, k, h, w, d, discrepancy, radius)
                comparisons += 1
    assert fallbacks > 0
    return comparisons, fallbacks


def check_pool_contraction():
    comparisons = 0
    configs = tuple(product((1, 2, 7), repeat=3))
    for wa, wb in product(configs, repeat=2):
        ra, rb = normalize(wa), normalize(wb)
        original = osc(tuple(log(a / b) for a, b in zip(ra, rb)))
        for cap in (1 / 3, .36, .46, .6, 1):
            xa, xb = capped(ra, 1.0, cap), capped(rb, 1.0, cap)
            clipped = osc(tuple(log(a / b) for a, b in zip(xa, xb)))
            assert clipped <= original + TOL
            comparisons += 1
    return comparisons


def check_pool_gap_bounds():
    comparisons = 0
    configs = ((1, 1, 1), (5, 2, 1), (2, 1, 7), (1, 5, 2), (1, 2, 6))
    for weights in product(configs, repeat=3):
        qs = [normalize(w) for w in weights]
        d = tuple(log(qs[1][i] / qs[0][i]) for i in range(3))
        geom = tuple(exp(fsum(log(q[i]) for q in qs) / len(qs)) for i in range(3))
        arith = tuple(fsum(q[i] for q in qs) / len(qs) for i in range(3))
        r = max(osc(tuple(log(q[i]) for q in qs)) for i in range(3))
        for mass, cap in ((.7, .25), (.7, .35), (.7, 1.0), (1.0, 1 / 3)):
            ga, aa = capped(geom, mass, cap), capped(arith, mass, cap)
            assert abs(dot(ga, d) - dot(aa, d)) <= mass * osc(d) * tanh(r * r / 32) + TOL
            comparisons += 1
        # Grouped tail alone has no conditional gap. Its difference to an
        # uncapped two-candidate geometric point uses the binary log-pool.
        center = normalize(tuple(sqrt(a * b) for a, b in zip(qs[0], qs[1])))
        assert abs(dot(center, d)) <= osc(d) ** 3 / 96 + TOL
    return comparisons


def candidate(head_mass, tilt):
    tail = normalize((exp(tilt), exp(-tilt)))
    return (head_mass, *((1 - head_mass) * u for u in tail))


def signed_gap(p, qa, qb):
    return dot(p, [log(b / a) for a, b in zip(qa, qb)])


def check_examples():
    teacher = (.5, .25, .25)
    for t in (1e-3, .01, .03, .2, .6, 2):
        b_head = 1 / (1 + exp(-t))
        a = candidate(.5, t)
        for first, b, c in (
            (True, candidate(b_head, 0), candidate(.5, -t)),
            (False, candidate(b_head, -t), candidate(.5, -3 * t)),
        ):
            geometric_tail = normalize(tuple((a[i] * b[i] * c[i]) ** (1 / 3) for i in (1, 2)))
            imputed = (.5, *(.5 * u for u in geometric_tail))
            actual = signed_gap(teacher, a, b)
            geom = signed_gap(imputed, a, b)
            grouped = signed_gap((.5, .5), (a[0], 1 - a[0]), (b[0], 1 - b[0]))
            if first:
                assert min(actual, geom) > 0 > grouped
            else:
                assert max(actual, grouped) < 0 < geom
            assert abs(actual - (geom if first else grouped)) < TOL

    # Two smooth candidates, one stored packet, two opposite true signs.
    for t in (.01, .03, .05, .10):
        zminus = log((1 + 3 * exp(-t)) / 4)
        zplus = log((1 + 3 * exp(t)) / 4)
        a = candidate(1 / (1 + exp(-t)), (log(3) - t) / 2)
        b = candidate(1 / (1 + exp(-t - t * t / 32)), (log(3) + t) / 2)
        other = (zplus - zminus) / (2 * t)
        actual1 = signed_gap((.5, .375, .125), a, b)
        actual2 = signed_gap((.5, .5 * other, .5 * (1 - other)), a, b)
        grouped = signed_gap((.5, .5), (a[0], 1 - a[0]), (b[0], 1 - b[0]))
        assert actual1 > 0 > grouped and abs(actual2 - grouped) < TOL

    # Lower-tick cap: zero latent error, but > Kh error.
    p = (.15, *(.149,) * 4, *(.254 / 6,) * 6)
    raw = capped(p[1:], .9, .1)
    assert abs(fsum(p[1:5]) - fsum(raw[:4]) - .196) < TOL


def choose(n, k):
    return comb(n, k) if 0 <= k <= n else 0


def hypergeom_set(size, sampled, observed, alpha, both):
    denominator = comb(size, sampled)
    tail_level = alpha / 2 if both else alpha
    keep = []
    for failures in range(size + 1):
        counts = [choose(failures, x) * choose(size - failures, sampled - x)
                  for x in range(sampled + 1)]
        low = sum(counts[:observed + 1])
        high = sum(counts[observed:])
        if low > denominator * tail_level and (not both or high > denominator * tail_level):
            keep.append(failures)
    return keep


def check_risk_coverage():
    alpha = Fraction(1, 20)
    models = 0
    for size in range(2, 17):
        for sampled in range(1, size + 1):
            for both in (False, True):
                sets = [hypergeom_set(size, sampled, x, alpha, both) for x in range(sampled + 1)]
                for failures in range(size + 1):
                    misses = sum(choose(failures, x) * choose(size - failures, sampled - x)
                                 for x, conf in enumerate(sets) if failures not in conf)
                    assert misses <= alpha * comb(size, sampled)
                    models += 1
    # Exact enumeration of confidence coverage of the finite-population residual bound.
    frames = 0
    for errors in product((-1, 0, 1), repeat=5):
        mean_error = sum(errors) / 5
        width = max(errors) - min(errors)
        for sampled in range(1, 6):
            rho = 1 - (sampled - 1) / 5 if 2 * sampled <= 5 else (1 - sampled / 5) * (1 + 1 / sampled)
            radius = width * sqrt(rho * log(2 / float(alpha)) / (2 * sampled))
            misses = sum(abs(fsum(labels) / sampled - mean_error) > radius + TOL
                         for labels in combinations(errors, sampled))
            assert misses <= alpha * comb(5, sampled)
            frames += 1
    upper = max(hypergeom_set(100, 8, 0, alpha, False))
    return models, frames, upper


if __name__ == "__main__":
    n, fallbacks = check_packet_grid()
    print(f"Packet contrast comparisons {n:,}; packet settings requiring the cap fallback {fallbacks:,}.")
    print(f"Hilbert cap comparisons {check_pool_contraction():,}.")
    print(f"Arithmetic-geometric comparisons {check_pool_gap_bounds():,}; cubic midpoint bounds checked.")
    check_examples()
    print("Two- and three-candidate sign reversals and the lower-tick counterexample checked.")
    models, frames, upper = check_risk_coverage()
    print(f"Hypergeometric coverage settings {models:,}; residual-bound frames {frames:,}.")
    print(f"Zero failures among 8 of 100 randomly selected libraries: one-sided 95% upper count {upper}.")
