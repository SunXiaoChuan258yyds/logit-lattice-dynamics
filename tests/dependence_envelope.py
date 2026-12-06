"""Exhaust all vertices and solve the marginal coupling LP on small cases."""
import itertools
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from dependence_envelope import envelope, evaluate_logits


def main():
    rng = np.random.default_rng(76209)
    largest_gap = 0.
    for n in range(1, 9):
        vertices = np.array(list(itertools.product([0., 1.], repeat=n)))
        constraints = np.vstack([np.ones(len(vertices)), vertices.T])
        for k in range(15):
            r = rng.choice(np.linspace(0, 1, 17), n)
            a = rng.uniform(.01, .9, n)
            if k % 3 == 0:
                a[0] *= 6.
            base = 1. + rng.uniform()
            values = np.log(base + vertices @ a)
            scores = envelope(base, a, r)
            for direction, field in ((1, "common"), (-1, "conditional_upper")):
                result = linprog(direction*values, A_eq=constraints, b_eq=np.r_[1.,r], bounds=(0,None), method="highs")
                assert result.success
                if direction == 1:
                    np.testing.assert_allclose(result.fun, scores[field], atol=1e-10)
                else:
                    tight = -result.fun
                    assert max(scores["systematic"], scores["conditional_witness"]) <= tight+1e-10
                    assert tight <= scores[field]+1e-10
                    largest_gap = max(largest_gap, scores[field]-tight)
            masses = np.prod(np.where(vertices, r, 1-r), axis=1)
            np.testing.assert_allclose(masses@values, scores["independent"], atol=1e-10)
    for z in [np.array([-2.,0.,3.]),np.array([-.1263,.0628,.25]),np.array([.5])]:
        p = np.exp(z-z.max()); p /= p.sum()
        scores=evaluate_logits(z,p,"bf16")
        assert scores["jensen"] <= scores["range_bound"] + 1e-14
    print(f"120 exact finite coupling LPs verified, largest conditional gap {largest_gap:.6g}")


if __name__ == "__main__":
    main()
