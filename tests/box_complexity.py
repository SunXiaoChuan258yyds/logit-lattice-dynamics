"""Exhaustive small-instance checks for the fixed-radius complexity results."""

from decimal import Decimal, ROUND_FLOOR, localcontext
from fractions import Fraction
from itertools import accumulate, combinations_with_replacement, product
from math import exp, log, sinh
from random import Random


def dec(value):
    if isinstance(value, Fraction):
        return Decimal(value.numerator) / Decimal(value.denominator)
    return Decimal(value)


def subset_masses(weights):
    masses = {0}
    for weight in weights:
        masses |= {v + weight for v in masses}
    return masses


def risk_curve(t):
    slope = (2 * t).exp() - 1
    target = 1 / (2 * t) - 1 / slope

    def value(mass):
        return (1 + slope * dec(mass)).ln() - 2 * t * dec(mass)

    return target, value


def dyadic_scale(tolerance):
    result = Fraction(1)
    while dec(result) >= tolerance:
        result /= 2
    return result


def round_dyadic(value, tolerance):
    step = dyadic_scale(tolerance)
    numerator = int((value / dec(step)).to_integral_value(rounding=ROUND_FLOOR))
    return numerator * step


def check_reductions():
    good = bad = 0
    inputs = [(1, 1), (1, 2), (3, 3, 3), (4, 4, 7, 1), (5, 8, 6, 3),
              (2**40 + 1, 2**40 + 1, 3, 3), (2**40, 2**40 + 1, 3, 3)]
    for t in map(dec, [Fraction(1, 256), 1, 3]):
        target, value = risk_curve(t)
        curvature = (1 - (-2 * t).exp()) ** 2
        d = dyadic_scale(min(target, 1 - 2 * target) / 8)
        gamma = dyadic_scale((-2 * t).exp() / 4)
        for integers in inputs:
            total = sum(integers)
            h = d / (1 << (total - 1).bit_length())
            c = round_dyadic(target, dec(gamma * h))
            weights = [2 * h * a for a in integers] + [c - h * total, 1 - c - h * total]
            assert sum(weights) == 1 and min(weights) > 0
            assert all(w.denominator.bit_count() == 1 for w in weights)
            scale = curvature * dec(h * h)
            threshold = dec(round_dyadic(value(target) - 5 * scale / 64, scale / 128))
            bit_gap = dec(dyadic_scale(scale / 64))
            yes = Fraction(total, 2) in subset_masses(integers)
            optimum = max(map(value, subset_masses(weights)))
            assert (optimum - threshold if yes else threshold - optimum) >= bit_gap
            logit_step = scale / (128 * (2 + 2 * t))
            unnormalized = [dec(round_dyadic(dec(w).ln(), logit_step)).exp() for w in weights]
            new_weights = [w / sum(unnormalized) for w in unnormalized]
            new_optimum = max(map(value, subset_masses(new_weights)))
            assert abs(new_optimum - optimum) <= scale / 128
            assert (new_optimum - threshold if yes else threshold - new_optimum) >= bit_gap
            good += int(yes)
            bad += int(not yes)
    return good, bad


def grouped_optimum(payload, repeat_mass, repeats, target, value):
    best = dec(0)
    for chosen in subset_masses(payload):
        count = (target - dec(chosen)) / dec(repeat_mass)
        low = int(count.to_integral_value(rounding=ROUND_FLOOR))
        for j in (low, low + 1):
            feasible = min(repeats, max(0, j))
            best = max(best, value(chosen + feasible * repeat_mass))
    return best


def check_near_uniform():
    cases = 0
    max_size = 0
    for t, eta in [(dec(1), dec("0.25")), (dec(2), dec("0.1"))]:
        target, value = risk_curve(t)
        curvature = (1 - (-2 * t).exp()) ** 2
        beta = dec(dyadic_scale(eta * (1 - 2 * target) / 128))
        for integers in [(1, 2), (3, 4, 7), (7, 8, 8), (2**25 + 1, 2**25 + 1, 2, 2)]:
            total = sum(integers)
            n = len(integers)
            size = (int(1 / target) + 1) * (n + 1)
            while not dec("1.3") * beta <= (size * target) % 1 <= dec("1.7") * beta:
                size += 1
            count = int(size * target)
            d = ((size * target) % 1) / (size - 2 * count)
            h = d / total
            base = (1 - 2 * d) / size
            raw = [base + 2 * h * a for a in integers]
            xi = curvature * beta**2 / dec(size * total)**2
            tolerance = min(xi / (128 * size * ((2 * t).exp() + t)), eta / (128 * size**2))
            repeated = round_dyadic(base, tolerance)
            payload = [round_dyadic(x, tolerance) for x in raw]
            last_mass = 1 - sum(payload) - (size - n - 1) * repeated
            payload.append(last_mass)
            assert max([*payload, repeated]) / min([*payload, repeated]) <= 1 + eta
            optimum = grouped_optimum(payload, repeated, size - n - 1, target, value)
            log_tol = min(xi / (64 * (2 + 2 * t)), eta / 64)
            unnormalized = [dec(round_dyadic(x.ln(), log_tol)).exp() for x in [*raw, base]]
            assert max(unnormalized) / min(unnormalized) <= 1 + eta
            normalizer = sum(unnormalized[:-1]) + (size - n) * unnormalized[-1]
            logits = [w / normalizer for w in unnormalized]
            other_optimum = grouped_optimum(logits[:-1], logits[-1], size - n, target, value)
            yes = Fraction(total, 2) in subset_masses(integers)
            threshold = dec(round_dyadic(value(target) - xi / 4, xi / 32))
            for risk in (optimum, other_optimum):
                assert (risk - threshold if yes else threshold - risk) >= xi / 8
            cases += 1
            max_size = max(max_size, size)
    return cases, max_size



def bracket(weights, target):
    ordered = sorted(weights)
    prefix = [0, *accumulate(ordered)]
    offset = 0
    for i in reversed(range(len(ordered))):
        if target <= prefix[i]:
            continue
        if target >= ordered[i]:
            offset += ordered[i]
            target -= ordered[i]
        else:
            return offset + prefix[i], offset + ordered[i]
    return offset, offset


def check_gaps():
    checked = 0
    for size in range(1, 7):
        for weights in combinations_with_replacement(range(1, 6), size):
            masses = sorted(subset_masses(weights))
            largest = max(y - x for x, y in zip(masses, masses[1:]))
            prefix = [0, *accumulate(weights)]
            assert largest == max(w - prefix[i] for i, w in enumerate(weights))
            for twice_target in range(2 * prefix[-1] + 1):
                target = Fraction(twice_target, 2)
                lo, hi = bracket(weights, target)
                assert lo <= target <= hi and hi - lo <= largest
                assert lo in masses and hi in masses
            checked += 1
    return checked


def trimmed_masses(weights, eps):
    masses = [0]
    ratio = 1 + eps / (2 * len(weights))
    for w in weights:
        merged = sorted(set(masses) | {v + w for v in masses})
        masses = [0]
        for x in merged[1:]:
            if x > ratio * masses[-1]:
                masses.append(x)
    return masses


def check_approximation():
    rng = Random(1023)
    seen_trimming = False
    for _ in range(40):
        integers = [rng.randrange(1, 100) for _ in range(8)]
        total = sum(integers)
        actual = subset_masses(integers)
        eps = Fraction(1, 4)
        retained = trimmed_masses(integers, eps)
        seen_trimming |= len(retained) < len(actual)
        _, value = risk_curve(dec(Fraction(rng.randrange(1, 9), 4)))
        optimum = max(value(Fraction(x, total)) for x in actual)
        approx = max(value(Fraction(x, total)) for x in retained)
        assert approx >= (1 - dec(eps)) * optimum
    assert seen_trimming


def check_tied_block():
    rng = Random(876)
    cases = 0
    for _ in range(30):
        raw = [2, *(rng.randrange(1, 20) for _ in range(5)), 5]
        p = [w / sum(raw) for w in raw]
        radii = [1.5, 1, 1, 1, 1, 1, 0.4]
        # Fix the largest radius up and the smallest down, then find the
        # tangent's interior target inside the five equal-radius coordinates.
        base = p[0] * exp(radii[0]) + p[-1] * exp(-radii[-1]) + sum(p[1:-1]) * exp(-1)
        target = (sinh(1) - base) / (2 * sinh(1))
        assert 0 < target < sum(p[1:-1])
        lo, hi = bracket(raw[1:-1], target * sum(raw))
        fixed = -p[0] * radii[0] + p[-1] * radii[-1] + sum(p[1:-1])

        def relaxed(x):
            return log(base + 2 * sinh(1) * x) + fixed - 2 * x

        upper = relaxed(target)
        lower = max(relaxed(x / sum(raw)) for x in (lo, hi))
        weights_sorted = sorted(p[1:-1])
        prefix = [0, *accumulate(weights_sorted)]
        max_gap = max(w - prefix[i] for i, w in enumerate(weights_sorted))
        values = []
        for signs in product([-1, 1], repeat=len(p)):
            e = [t * sign for t, sign in zip(radii, signs)]
            values.append(log(sum(w * exp(y) for w, y in zip(p, e)))
                          - sum(w * y for w, y in zip(p, e)))
        assert lower <= max(values) + 1e-14 <= upper + 2e-14
        assert upper - lower <= max_gap**2 / 2 + 1e-14
        cases += 1
    return cases


if __name__ == "__main__":
    with localcontext() as ctx:
        ctx.prec = 100
        yes, no = check_reductions()
        near_uniform, largest = check_near_uniform()
        check_approximation()
    print(f"Dyadic probabilities and logits: {yes} yes and {no} no reductions.")
    print(f"Nearly uniform reductions: {near_uniform} instances, up to {largest} atoms.")
    print(f"Exact gap and constructive brackets: {check_gaps()} weight vectors.")
    print(f"Relative approximation: 40 instances. Mixed-radius tied blocks: {check_tied_block()}.")

