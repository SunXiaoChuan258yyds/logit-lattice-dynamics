"""Recheck the finite-catalogue construction and risk constants using only the standard library."""
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
V = 248_320
H = V // 2
LAMBDA = Fraction(H, 2048)
ETA = 4 * LAMBDA / 2**53


def check_receipt():
    source = json.loads((HERE / "catalogue-native.json").read_bytes())
    pair_source = json.loads((HERE / "dyadic/certificate.json").read_bytes())
    assert source["writer"] == pair_source["writer_dll_sha256"]
    assert source["scorer"] == pair_source["scorer_dll_sha256"]
    n = source["rows"]
    k = source["blocks"]
    d = source["signs_per_block"]
    repeat, unused = divmod(n * H, k * d)
    assert (repeat, unused) == (source["repeat"], source["neutral"])
    inner = source["block_inner_products"]
    scores = {}
    for j in product((-1, 1), repeat=k):
        entry = source["files"][",".join(map(str, j))]
        agreement = sum(a * b for a, b in zip(j, inner))
        gap_ticks = repeat * (k*d - agreement)
        predicted = Fraction(gap_ticks, 2 * 2048 * n)
        measured = sum(Fraction(x) for x in entry["row_losses"]) / n
        assert predicted == measured == Fraction(entry["mean"])
        scores[j] = measured
    checked = 0
    for size in range(1, len(scores) + 1):
        for subset in combinations(scores, size):
            winner = min(subset, key=scores.get)
            assert winner == max(subset, key=lambda j: sum(a*b for a,b in zip(j,inner)))
            checked += 1
    assert checked == source["nonempty_subsets_checked"] == 255
    return checked


def check_range():
    # k = min(floor(log2 M), NH). Cover both discontinuities and full saturation
    # by sweeping this integer directly; avoid allocating gigantic catalogues.
    examples = 0
    for n in (1, 2, 147_838, 299_999_999, 300_000_000):
        slots = n * H
        for gamma in map(Fraction, ("1", "1/3", "1/10000", "1/100000000", "1/1000000000000000")):
            budget = LAMBDA**2 / (768*gamma**2)
            for log_m in (1, 2, 4, 15, H-1, slots-1, slots, slots+1, 5*slots):
                k = min(slots, log_m)
                d = min(slots//k, int(budget))
                repeat = slots//(k*d)
                fraction = Fraction(k*d*repeat, slots)
                assert 1 <= d and Fraction(1,2) <= fraction <= 1
                assert 48*d*(gamma+ETA)**2 <= (fraction*LAMBDA)**2
                assert 2*k*d >= min(slots, log_m / gamma**2)
                examples += 1
    return examples


if __name__ == "__main__":
    print(f"Verified {check_receipt()} native submenus and {check_range()} integer parameter regimes.")
