"""Independent finite checks of the rounding model, with no model or corpus I/O.

Logits are measured in grid spacings.  Choosing rational b = exp(h) makes
every phase weight, softmax probability and inverse calculation exact.
Run directly with Python 3.10+.
"""

from fractions import Fraction as F
from itertools import combinations_with_replacement, product
from math import exp, floor, log
from random import Random


def phase_states(logits, base):
    """Enumerate actual floor(x + u) outcomes by their threshold midpoints."""
    boundaries = {F(0), F(1)}
    for value in logits:
        boundaries.add(1 - (value - floor(value)))
    boundaries = sorted(boundaries)
    for left, right in zip(boundaries, boundaries[1:]):
        u = (left + right) / 2
        levels = [floor(value + u) for value in logits]
        powers = [base**level for level in levels]
        total = sum(powers)
        yield right - left, levels, [value / total for value in powers]


def mean_prediction(logits, base):
    probabilities = [F(0)] * len(logits)
    for mass, _, prediction in phase_states(logits, base):
        for i, value in enumerate(prediction):
            probabilities[i] += mass * value
    return probabilities


def invert(target, base):
    """Use multiplicative comparisons in place of floating-point logarithms."""
    if any(p <= 0 for p in target) or sum(target) != 1:
        raise ValueError("An equilibrium requires a positive probability vector.")
    levels, powers = [], []
    for p in target:
        exponent, weight = 0, F(1)
        while weight > p:
            exponent -= 1
            weight /= base
        levels.append(exponent)
        powers.append(weight)
    order = sorted(range(len(target)), key=lambda i: target[i] / powers[i], reverse=True)
    raw = [target[i] / powers[i] for i in order]
    normalizer = sum(powers)
    masses = []
    for j in range(len(order) - 1):
        normalizer += (base - 1) * powers[order[j]]
        masses.append(normalizer * (raw[j] - raw[j + 1]) / (base - 1))
    equal_weight = sum(powers) * (base * raw[-1] - raw[0]) / (base - 1)
    assert equal_weight > 0 and min(masses) >= 0 and sum(masses) + equal_weight == 1
    logits = [F(x) for x in levels]
    for j, index in enumerate(order):
        logits[index] += sum(masses[j:])
    return logits


def check_global_inverse():
    rng = Random(7394)
    for base in map(F, ("3/2", "2", "5", "25")):
        for size in range(2, 8):
            for _ in range(12):
                counts = [rng.randrange(1, 100) for _ in range(size)]
                target = [F(n, sum(counts)) for n in counts]
                logits = invert(target, base)
                assert mean_prediction(logits, base) == target
                assert mean_prediction([z + F(13, 11) for z in logits], base) == target
                assert (max(logits) - min(logits) <= 1) == (max(target) <= base * min(target))
                arbitrary = [F(rng.randrange(-48, 49), 11) for _ in counts]
                recovered = invert(mean_prediction(arbitrary, base), base)
                assert len({a - b for a, b in zip(arbitrary, recovered)}) == 1
        for counts in ([1, 1, 1], [4, 2, 2], [8, 4, 2, 1]):
            target = [F(n, sum(counts)) for n in counts]
            assert mean_prediction(invert(target, base), base) == target


def check_transient():
    target, base = [F(1, 2), F(1, 3), F(1, 6)], F(5)
    relative_step = F(3, 7)
    size = len(target)
    logits = [F(0)] * size
    for n in range(11):
        for j in range(1, size):
            response = j + F(size, base - 1)
            gap = (target[j - 1] - target[j]) * response
            assert logits[j - 1] - logits[j] == gap * (1 - (1 - relative_step / response)**n)
        pred = mean_prediction(logits, base)
        logits = [z + relative_step * (p - q) for z, p, q in zip(logits, target, pred)]


def check_lattice_criterion():
    for counts in ([4, 3, 2], [5, 2, 1], [2, 2, 2], [6, 6, 1]):
        n, size = sum(counts), len(counts)
        for base in map(F, (2, 3, 9, 81, 6561)):
            uniform_optimal = all(
                base**sum(counts[:j]) <= (1 + F(j, size) * (base - 1))**n
                for j in range(1, size)
            )
            # exp(n * CE) compares every candidate exactly.
            uniform_score = size**n
            best = uniform_score
            for coordinates in combinations_with_replacement(range(5), size):
                levels = list(reversed(coordinates))
                numerator = sum(base**level for level in levels)**n
                score = numerator / base**sum(k * c for k, c in zip(levels, counts))
                best = min(best, score)
            assert (best == uniform_score) == uniform_optimal


def check_limits():
    target = [F(1, 2), F(1, 3), F(1, 6)]
    base = F(2)**160
    h = log(base)
    logits = invert(target, base)
    # Accumulate the expected hard-label loss from phase and target outcomes.
    draw_loss = 0.0
    low_probability = F(0)
    for mass, levels, probabilities in phase_states(logits, base):
        for p, level, pred in zip(target, levels, probabilities):
            draw_loss -= float(mass * p) * log(pred)
            if level < max(levels):
                low_probability += mass * p
    slope = F(5, 36)
    assert abs(float(low_probability - slope)) < 1e-12
    constant = log(2) / 3 + log(3) / 2
    assert abs(draw_loss - float(slope) * h - constant) < 1e-10
    top = max(logits)
    clean = sum(float((top - z) * p) * h for z, p in zip(logits, target))
    clean += log(sum(exp(float(z - top) * h) for z in logits))
    assert abs(clean - float(slope) * h) < 1e-8

    fixed = [F(9, 13), F(3, 13), F(2, 13)]
    for i in range(len(fixed)):
        high_loss_probability = sum(
            mass for mass, _, p in phase_states(fixed, base) if base * p[i]**2 < 1
        )
        assert high_loss_probability == max(fixed) - fixed[i]


def check_couplings():
    # Every two-class Bernoulli coupling is an affine interpolation between
    # the two endpoints of its Fréchet interval. Compare the costs at both.
    base = F(7)
    for a, b in product((F(1, 5), F(2, 5), F(3, 5), F(4, 5)), repeat=2):
        def expected_log_normalizer(joint):
            cells = [(1 - a - b + joint, 2), (a + b - 2 * joint, 1 + base), (joint, 2 * base)]
            return sum(float(w) * log(x) for w, x in cells)

        assert expected_log_normalizer(min(a, b)) <= expected_log_normalizer(max(0, a + b - 1))


if __name__ == "__main__":
    for check in (check_global_inverse, check_transient, check_lattice_criterion, check_limits, check_couplings):
        check()
        print(f"{check.__name__} passed")
