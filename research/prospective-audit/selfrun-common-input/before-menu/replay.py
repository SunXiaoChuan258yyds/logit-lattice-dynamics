"""Paired pilot bounds and finite-roster replay, Python standard library only."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path


def harmonic(x, y):
    return x * y / (x + y) if x + y else x * y


def paired_bounds(a, b, t, w):
    return (a - b - harmonic(a, w) - harmonic(b, t),
            a - b + harmonic(a, t) + harmonic(b, w))


def upper_witness(a, b, t, w):
    # Each tuple gives a group weight and its four menu probabilities.
    out = []
    if a + t:
        out.append((a + t, (a / (a + t), 0, t / (a + t), 0)))
    if b + w:
        out.append((b + w, (0, b / (b + w), 0, w / (b + w))))
    return out


def direct(table):
    a, b, t, _ = table
    return (a + t) ** 2 - (b + t) ** 2


def compositions(n):
    for a in range(n + 1):
        for b in range(n - a + 1):
            for t in range(n - a - b + 1):
                yield tuple(Fraction(i, n) for i in (a, b, t, n - a - b - t))


def check():
    checked = 0
    for table in compositions(18):
        a, b, t, w = table
        lower, upper = paired_bounds(*table)
        assert lower <= direct(table) <= upper
        for target, values in [(upper, table), (-lower, (b, a, t, w))]:
            mixture = upper_witness(*values)
            means = tuple(sum(weight * row[j] for weight, row in mixture) for j in range(4))
            assert means == values
            assert sum(weight * direct(row) for weight, row in mixture) == target
        checked += 1
    return checked


def finite_samples(counts, delta, candidates, rerun, overhead):
    # Independent target groups; exactly one paired probe in each group.
    n = sum(counts)
    if n == 0 or min(counts) < 0 or not 0 < delta < 1 or candidates < 1 or rerun <= 0:
        raise ValueError("Require nonnegative counts, positive total, H>=1, F>0, 0<delta<1")
    eps = math.sqrt(math.log(8 * candidates / delta) / (2 * n))
    lo = [max(0, c / n - eps) for c in counts]
    hi = [min(1, c / n + eps) for c in counts]
    # These substitutions also bound each harmonic term without joint optimization.
    lower = max(-1., lo[0] - hi[1] - harmonic(hi[0], hi[3]) - harmonic(hi[1], hi[2]))
    upper = min(1., hi[0] - lo[1] + harmonic(hi[0], hi[2]) + harmonic(hi[1], hi[3]))
    net = rerun * lower - overhead, rerun * upper - overhead
    return {"groups": n, "simultaneous_confidence": 1 - delta, "comparisons": candidates,
            "net_savings_interval": net,
            "decision": "A" if net[0] > 0 else "B" if net[1] < 0 else "undetermined"}


def replay():
    path = Path(__file__).resolve().parents[1] / "heldout-layout"
    tables = []
    for family in ("lfm350", "smol360"):
        scopes = json.loads((path / (family + "-forecast.json")).read_text())["scopes"]
        for scope in ("python", "rfc"):
            counts = [0, 0, 0, 0]
            for row in scopes[scope]["decisions"].values():
                eligible = row["eligible"]
                pair = (bool(eligible["bitmapmix.avx2"]), bool(eligible["bitmap.avx2"]))
                counts[{(True, False): 0, (False, True): 1,
                        (True, True): 2, (False, False): 3}[pair]] += 1
            assert sum(counts) == 84
            tables.append(counts)
    totals = list(map(sum, zip(*tables)))
    assert totals == [8, 6, 322, 0]
    bounds = paired_bounds(*(Fraction(x, 336) for x in totals))
    iid = sum(direct(tuple(Fraction(x, 84) for x in row)) for row in tables) / 4
    distinct = {}
    for size in range(1, 85):
        num = sum(math.comb(a + t, size) - math.comb(b + t, size) for a, b, t, w in tables)
        distinct[size] = Fraction(num, 4 * math.comb(84, size))
    return {"order": ["mixed only", "pure only", "both", "neither"],
            "forecast_tables": tables, "one_pilot_population_bounds_iid": list(map(float, bounds)),
            "two_draws_with_replacement": float(iid),
            "two_distinct_menus": float(distinct[2]),
            "maximizing_distinct_batch_size": max(distinct, key=distinct.get),
            "max_distinct_savings_reruns": float(max(distinct.values())),
            "distinct_batch_sizes_with_zero_difference": [i for i, delta in distinct.items() if delta == 0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", nargs=4, type=int, metavar=("A_ONLY", "B_ONLY", "BOTH", "NEITHER"))
    parser.add_argument("--delta", type=float, default=.05)
    parser.add_argument("--comparisons", type=int, default=1)
    parser.add_argument("--rerun", type=float, default=1.)
    parser.add_argument("--overhead", type=float, default=0.)
    args = parser.parse_args()
    if args.counts is None:
        result = {"exact_rational_tables_checked": check(), **replay()}
    else:
        result = finite_samples(args.counts, args.delta, args.comparisons, args.rerun, args.overhead)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
