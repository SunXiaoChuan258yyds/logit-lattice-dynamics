"""Audit fixed-width lengths, machine errors, and stochastic selection on native fixtures."""
import argparse
import ctypes
import itertools
import json
import math
from decimal import Decimal as D, getcontext
from fractions import Fraction as F
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent
sys.path.insert(0, str(NATIVE))
sys.path.insert(0, str(NATIVE.parents[2] / "native" / "orbits"))
from native_oracle import SOURCE, ZIG, compiled_oracle, subset
from check_cpp_writer import compiled_writer

V, N = 248320, 147838
MASS_MAX = F(101, 100)
getcontext().prec = 65


def decimal(value):
    value = F(value)
    return D(value.numerator) / D(value.denominator)


def exact_binomial(n, k):
    """Build the full integer by multiplying its prime powers in balanced pairs."""
    sieve = bytearray([1]) * (n + 1)
    for prime in range(2, math.isqrt(n) + 1):
        if sieve[prime]:
            sieve[prime*prime::prime] = bytes((n - prime*prime) // prime + 1)
    def factorial_valuation(size, prime):
        valuation = 0
        while size:
            size //= prime
            valuation += size
        return valuation
    factors = []
    for prime in range(2, n + 1):
        if sieve[prime]:
            exponent = (factorial_valuation(n, prime) - factorial_valuation(k, prime)
                        - factorial_valuation(n - k, prime))
            if exponent:
                factors.append(prime**exponent)
    while len(factors) > 1:
        pairs = [a * b for a, b in zip(factors[::2], factors[1::2])]
        factors = pairs + (factors[-1:] if len(factors) % 2 else [])
    return factors[0] if factors else 1


def safety_bounds():
    u32 = F(1, 2**24)
    tiny = F(1, 2**150)
    # Both binary32 additions land in [-16,84]. Any denormal product
    # rounding is covered, even without using the active-probability grid.
    rounding = MASS_MAX * (2 * F(1, 2**18) + 84 * u32) + V * tiny
    unsigned = 84 * MASS_MAX * (1 + u32) + V * tiny
    assert unsigned < 85
    gv = F(V, 2**53 - V)
    gn = F(N + 2, 2**53 - N - 2)
    bias = 2 * (rounding + 85 * gv + 85 * (1 + gv) * gn)
    output = {"two_action_machine_bias": str(decimal(bias)), "rates": {}}
    for q in (2 * V, 5 * V // 4):
        maximum_sum = math.floor(q * MASS_MAX) + V
        count = exact_binomial(maximum_sum + V, V)
        rank_bits = (count - 1).bit_length()
        a = D(71 * V) / (D(q) * D(N * V).sqrt())
        cantelli = decimal(bias) + a / 4
        hoeffding = decimal(bias) + a / (2 * D(1).exp().sqrt())
        assert cantelli < D("0.0001")
        output["rates"][str(q)] = {
            "largest_sum": maximum_sum, "rank_bits": rank_bits,
            "bits_per_row_with_mass64": rank_bits + 64,
            "bits_per_coordinate": str(D(rank_bits + 64) / D(V)),
            "cantelli_expected_regret": str(cantelli),
            "hoeffding_expected_regret": str(hoeffding),
        }
    return output


def subset_rank(row):
    # Map sum <= L into V distinct stars-and-bars locations in [0,L+V).
    cumulative = 0
    rank = 0
    for j, y in enumerate(row):
        cumulative += y
        rank += math.comb(j + cumulative, j + 1)
    return rank


def unrank_row(rank, v, limit):
    bars = []
    top = limit + v - 1
    for k in range(v, 0, -1):
        while math.comb(top, k) > rank:
            top -= 1
        rank -= math.comb(top, k)
        bars.append(top)
        top -= 1
    assert rank == 0
    bars.reverse()
    return tuple(b - a - 1 for a, b in zip([-1] + bars, bars))


def check_enumeration():
    checked = 0
    for v in range(1, 5):
        for limit in range(7):
            rows = [r for r in itertools.product(range(limit + 1), repeat=v)
                    if sum(r) <= limit]
            assert exact_binomial(limit + v, v) == math.comb(limit + v, v)
            ranks = [subset_rank(r) for r in rows]
            assert sorted(ranks) == list(range(math.comb(limit + v, v)))
            assert all(unrank_row(k, v, limit) == r for k, r in zip(ranks, rows))
            checked += len(rows)
    return checked


def mean_of_repeated_row(x):
    total = 0.0
    for _ in range(N):
        total += x
    return total / N


def check_menu(oracle, words, prob, a, b, rng, q, trials=384):
    # Taking a zero-logit target reads the program's exact rounded normalizer
    # out of its candidate NLL field, without substituting another libm.
    sa = oracle.score(a, words, int(np.argmax(a)))
    sb = oracle.score(b, words, int(np.argmax(b)))
    ca, cb = F(sa["nll"]), F(sb["nll"])
    assert 0 <= ca <= 13 and 0 <= cb <= 13
    target = F(mean_of_repeated_row(sa["kld"])) - F(mean_of_repeated_row(sb["kld"]))
    dz = b.astype(np.float64) - a.astype(np.float64)
    levels, ids = np.unique(np.c_[prob, dz], axis=0, return_counts=True)
    groups = [(F(float(p)), F(float(d)), int(n)) for (p, d), n in zip(levels, ids)]
    m = sum(p * n for p, _, n in groups)
    mid = (max(d for _, d, _ in groups) + min(d for _, d, _ in groups)) / 2
    ideal = sum(n * p * (d + ca - cb) for p, d, n in groups)
    assert m <= MASS_MAX and (m * 2**47).denominator == 1
    assert abs(target - ideal) < F(26, 10**6)
    # On N repetitions the exact distribution of each grouped rounding count
    # is binomial. This Monte Carlo check uses fixed reproducible pseudorandom
    # draws. The capacity and expected regret proofs use independent fair bits.
    estimate = np.full(trials, float(m * (mid + ca - cb)))
    for p, d, n in groups:
        ticks = p * q
        integer = math.floor(ticks)
        upward = rng.binomial(N * n, float(ticks - integer), size=trials)
        estimate += float((d - mid) / (q * N)) * (integer * N * n + upward)
    # Ties select A. A positive D = K_A-K_B requires B.
    errors = int(np.count_nonzero((estimate > 0) != (target > 0)))
    return {
        "active": int(np.count_nonzero(prob)), "mass": float(m),
        "normalizers": [float(ca), float(cb)], "ideal_gap": float(ideal),
        "actual_gap": float(target), "trials": trials, "wrong": errors,
        "sample_mean_regret": errors * abs(float(target)) / trials,
    }


def fixtures():
    rng = np.random.default_rng(362843)
    q = 5 * V // 4
    levels = 2048
    counts = np.full(levels, V // levels)
    counts[:V % levels] += 1
    teacher = np.repeat(np.arange(levels, dtype="<f4") / np.float32(levels - 1), counts)
    with compiled_oracle() as oracle, compiled_writer(SOURCE, ZIG) as (write, writer_info):
        expf = oracle.crt.expf
        expf.argtypes = [ctypes.c_float]
        expf.restype = ctypes.c_float
        def physical(logits):
            row = write(logits)
            _, lp, active = subset(row, V)
            table, inverse = np.unique(lp, return_inverse=True)
            probs = np.asarray([expf(float(x)) if x > -16 else 0. for x in table])[inverse]
            assert np.all((lp[active] <= 0) & (probs[active] >= 2**-24))
            return row, probs
        row, p = physical(rng.permutation(teacher))
        width = F(float(p.max())) - F(float(p.min()))
        cert = json.loads((NATIVE / "bounded-machine.json").read_text())
        witness_bias = 2 * (D(str(cert["row_expression_and_sum_error_upper"]))
                            + D(str(cert["mean_aggregation_error_upper"]))) + D("1e-17")
        scale = 48 * decimal(width) * D(V) / D(N * V).sqrt()
        one_bit = {
            "p_min": float(p.min()), "p_max": float(p.max()),
            "cantelli_expected_regret": str(witness_bias + scale / 4),
            "hoeffding_expected_regret": str(witness_bias + scale / (2 * D(1).exp().sqrt())),
        }
        assert D(one_bit["hoeffding_expected_regret"]) < D("0.0001")
        perm = rng.permutation(V)
        s = np.zeros(V, dtype=bool)
        s[perm[:V//2]] = True
        mid = round(96 * p[s].sum() / p.sum() * 2**14) / 2**14
        records = {}
        for offset in (-1, 0, 1):
            u = mid + offset * 2**-14
            a = np.where(s, u - 96., 0.).astype("<f4")
            b = np.where(s, 0., -u).astype("<f4")
            records[f"dense_half_{offset:+d}"] = check_menu(oracle, row, p, a, b, rng, q)
        # A distinct physical teacher has a large inactive region. Its query
        # has unequal group sizes, more than two levels and unequal normalizers.
        t = np.full(V, -23., dtype="<f4")
        t[perm[:7000]] = 0.
        t[perm[7000:21000]] = -2.
        row, p = physical(t)
        a = np.where(s, -71., 0.).astype("<f4")
        b = np.full(V, -3., dtype="<f4")
        b[perm[:V//3]] = 0.
        b[perm[-19:]] = -68.
        records["sparse_unequal"] = check_menu(oracle, row, p, a, b, rng, q)
        return {"one_bit_type_class": one_bit, "physical_repeated_rows": records,
                "fixture_rounding_grid_Q": q,
                "source_sha256": oracle.metadata["source_sha256"],
                "writer_dll_sha256": writer_info["row_dll_sha256"],
                "ucrt_sha256": oracle.metadata["ucrt_sha256"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    data = safety_bounds()
    data["small_rank_roundtrips"] = check_enumeration()
    data.update(fixtures())
    serialized = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if args.save:
        (HERE / "certificate.json").write_bytes(serialized.encode("utf8"))
    print(serialized, end="")
