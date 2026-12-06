"""Small exact-arithmetic checks for the residual teacher packet. Run with Python."""
from fractions import Fraction as F
from itertools import product


def expectation(weights, values):
    return sum(p * x for p, x in zip(weights, values))


def variance(weights, values):
    mean = expectation(weights, values)
    return expectation(weights, [(x - mean) ** 2 for x in values])


def total_variation(left, right):
    return sum(abs(a - b) for a, b in zip(left, right)) / 2


def scores_and_weights(matrix, score):
    positive_count = len(matrix)
    return [(mass, score[i] - score[positive_count + j])
            for i, row in enumerate(matrix)
            for j, mass in enumerate(row) if mass]


def check_couplings():
    # Marginals (1/3,2/3) and (1/4,3/4). Every 2-by-2 coupling has one free entry.
    a, b = F(1, 3), F(1, 4)
    independent = a * b
    lower = a * (1 - a) + b * (1 - b)
    scores = list(product((0, 1), repeat=4))
    for k in range(7):
        first = F(k, 24)
        joint = [[first, a - first], [b - first, 1 - a - b + first]]
        worst_variance = maximum_range = 0
        for score in scores:
            weights, values = zip(*scores_and_weights(joint, score))
            target = expectation((a,1-a), score[:2]) - expectation((b,1-b), score[2:])
            assert sum(weights) == 1 and expectation(weights, values) == target
            worst_variance = max(worst_variance, variance(weights, values))
            maximum_range = max(maximum_range, max(values) - min(values))
        assert maximum_range == 2 and worst_variance >= lower
        if first == independent:
            assert worst_variance == lower
    for joint, expected_range in [([[F(1)]], 0), ([[F(1, 3), F(2, 3)]], 1),
                                  ([[F(3, 4)], [F(1, 4)]], 1)]:
        width = 0
        for score in product((0, 1), repeat=len(joint) + len(joint[0])):
            _, values = zip(*scores_and_weights(joint, score))
            width = max(width, max(values) - min(values))
        assert width == expected_range


def check_adaptive_query():
    # Equal three-atom residual marginals, with the same ID sampled twice on each side.
    t = F(1, 4)
    uniform = (F(1, 3),) * 3
    empirical = (F(1), F(0), F(0))
    delta = [t * (x - y) for x,y in zip(empirical, uniform)]
    errors = delta + [-v for v in delta]
    worst = max(abs(expectation(errors, score)) for score in product((0,1), repeat=6))
    assert worst == 2 * t * total_variation(empirical, uniform) == F(1, 3)
    assert worst >= 2 * t * (1 - F(2, 3))


def check_superiority_counterexample():
    t, epsilon = F(1, 10), F(1, 1000)
    p = (1 - 2*epsilon, epsilon, epsilon)
    anchor = (p[0] - t, epsilon + t/2, epsilon + t/2)
    scores = (F(0), F(1, 2), -F(1, 2))
    assert total_variation(p, anchor) == t
    residual_mean = scores[0] - (scores[1] + scores[2]) / 2
    assert expectation(p,scores) == expectation(anchor,scores) + t*residual_mean
    signed_one_pair_variance = t*t*variance((F(1, 2),F(1, 2)),scores[1:])
    two_direct_id_variance = variance(p,scores) / 2
    assert signed_one_pair_variance == 10 * two_direct_id_variance
    zero_scores = (F(7,3),)*3
    assert total_variation(p,p) == 0 and expectation(p,zero_scores) == F(7,3)


if __name__ == "__main__":
    check_couplings()
    check_adaptive_query()
    check_superiority_counterexample()
    print("Exact checks passed: unbiasedness, coupling minimax, range, adaptive contrast, direct-ID counterexample.")

