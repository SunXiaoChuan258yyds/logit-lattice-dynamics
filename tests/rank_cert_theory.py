"""Small independent numerical checks of the rank-certificate derivations."""
import itertools
import math
import unittest

import numpy as np


def polytope_vertices(boxes, tail_count):
    """Enumerate bases of the full primal system for small instances."""
    k = len(boxes)
    width = k + tail_count
    basis = np.eye(width)
    constraints = []
    for j, (lower, upper) in enumerate(boxes):
        constraints.extend([(-basis[j], -lower), (basis[j], upper)])
    for j in range(k - 1):
        constraints.append((basis[j + 1] - basis[j], 0.0))
    for i in range(k, width):
        constraints.extend([(-basis[i], 0.0), (basis[i] - basis[k - 1], 0.0)])
    matrix = np.stack([row for row, _ in constraints])
    rhs = np.array([bound for _, bound in constraints])
    vertices = []
    for active in itertools.combinations(range(len(rhs)), width - 1):
        a = np.vstack([np.ones(width), matrix[list(active)]])
        b = np.r_[1.0, rhs[list(active)]]
        try:
            p = np.linalg.solve(a, b)
        except np.linalg.LinAlgError:
            continue
        if np.all(matrix @ p <= rhs + 1e-12):
            vertices.append(p)
    if not vertices:
        raise AssertionError("Empty test polytope")
    return np.stack(vertices)


def scalar_dual(direction, boxes):
    k = len(boxes)

    def value(lam):
        w = direction[:k] - lam
        w[-1] += np.maximum(direction[k:] - lam, 0.0).sum()
        objective = lam
        for box, indices in itertools.groupby(range(k), boxes.__getitem__):
            run = w[list(indices)]
            objective += box[0] * run.sum()
            objective += (box[1] - box[0]) * max(0.0, run.cumsum().max())
        return objective

    left, right = float(direction.min()), float(direction.max())
    for _ in range(100):
        a = (2 * left + right) / 3
        b = (left + 2 * right) / 3
        if value(a) <= value(b):
            right = b
        else:
            left = a
    return value((left + right) / 2)


class RankCertificateTheory(unittest.TestCase):
    def test_scalar_dual_against_full_primal_vertices(self):
        rng = np.random.default_rng(20261206)
        panels = [
            ([(0.59, 0.61)], 2),
            ([(0.21, 0.30), (0.21, 0.30)], 3),
            ([(0.23, 0.28), (0.20, 0.23), (0.20, 0.23)], 3),
            ([(0.30, 0.30), (0.24, 0.27)], 3),
        ]
        for boxes, tail_count in panels:
            vertices = polytope_vertices(boxes, tail_count)
            for _ in range(10):
                direction = rng.integers(-4, 5, size=vertices.shape[1]).astype(float)
                expected = float(np.max(vertices @ direction))
                self.assertAlmostEqual(scalar_dual(direction, boxes), expected, places=10)

    def test_tv_diameter_with_odd_and_nearly_full_tails(self):
        for n in range(1, 8):
            for m in np.linspace(0, n, num=2*n+1):
                packed = np.clip(m - np.arange(n), 0.0, 1.0)
                expected = max(sum(abs(x - y) for x, y in zip(packed, p)) / 2
                               for p in set(itertools.permutations(packed)))
                self.assertAlmostEqual(expected, min(m, n-m, n//2))

    def test_self_score_certifies_three_token_example(self):
        h = math.exp(-0.5)
        v = (1 - h) / 2
        floor = 0.003
        a = np.array([h, v, v])
        direction = np.array([-0.1, -1.0, 1.0])
        floor_threshold_lower = a @ np.log1p(-0.15 * direction)
        self.assertGreater(floor_threshold_lower, floor)
        self.assertGreater(a @ direction + 2 * math.sqrt(floor / 2), 0)
        s = v * math.sqrt(-math.expm1(-floor / v))
        for sign in (-1, 1):
            p = np.array([h, v + sign * s, v - sign * s])
            self.assertAlmostEqual(a @ np.log(a / p), floor)
            self.assertLess(p @ direction, 0)
        self.assertGreater(np.array([h, 1e-5, 2*v - 1e-5]) @ direction, 0)

    def test_exact_floor_with_slack_on_maximizing_face(self):
        # A single head of mass .30 gives three omitted tokens a common cap.
        cap, mass = 0.30, 0.70
        rest = mass - cap
        at_face_center = cap * (rest / 2)**2
        at_vertex = cap**2 * (rest - cap)
        target_product = math.sqrt(at_face_center * at_vertex)
        discr = rest**2 - 4 * target_product / cap
        y1 = (rest + math.sqrt(discr)) / 2
        y2 = rest - y1
        self.assertTrue(0 < y2 < y1 < cap)
        self.assertAlmostEqual(cap + y1 + y2, mass)
        self.assertAlmostEqual(cap * y1 * y2, target_product)
        # A score on the first coordinate alone still attains its cap after
        # imposing this exact intermediate product.


if __name__ == "__main__":
    unittest.main()
