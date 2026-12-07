"""Verify the seven-case obstruction from the two released interval tables and row selection."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
from fractions import Fraction
from itertools import combinations
from pathlib import Path


GRID = 1 << 40
GAMMA = Fraction(1, 10_000)
MAX_READS = 7


def row_key(record):
    return record["case"], int(record["stratum"]), int(record["position"])


def grid_interval(lo, hi):
    """Round serialized binary64 endpoints outwards using exact rational arithmetic."""
    lo, hi = float(lo), float(hi)
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError("Invalid real interval")
    return math.floor(Fraction.from_float(lo)*GRID), math.ceil(Fraction.from_float(hi)*GRID)


def reverse(interval):
    lo, hi = interval
    return -hi, -lo


def total(intervals):
    lower = upper = 0
    for lo, hi in intervals:
        lower += lo
        upper += hi
    return lower, upper


def report_interval(interval, denominator):
    lo, hi = interval
    return dict(lower_ticks=lo, upper_ticks=hi, denominator=denominator,
                lower_nat_per_token=lo/denominator, upper_nat_per_token=hi/denominator)


def csv_rows(data):
    return csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))


def run(directory):
    directory = Path(directory)
    files = {name: (directory/name).read_bytes() for name in
             ("selection.json", "opened-bounds.csv", "fp32-witness.csv")}
    rows = [row_key(x) for x in json.loads(files["selection.json"])["rows"]]
    keys = set(rows)
    cases = sorted({case for case, _, _ in keys})
    if len(rows) != 168 or len(keys) != 168 or len(cases) != 21:
        raise ValueError("Expected 168 distinct positions in 21 cases")
    for case in cases:
        positions = [(s, p) for c, s, p in rows if c == case]
        if sorted(s for s, _ in positions) != list(range(8)) or len({p for _, p in positions}) != 8:
            raise ValueError(f"Invalid strata or repeated position in {case}")
    denominator = len(rows)*GRID

    actual = {}
    names = set()
    for r in csv_rows(files["opened-bounds.csv"]):
        key = row_key(r)
        a, b = r["a"], r["b"]
        if key not in keys or a == b or key in actual.get((a, b), {}):
            raise ValueError("Unexpected or duplicate opened comparison")
        interval = grid_interval(r["lower"], r["upper"])
        actual.setdefault((a, b), {})[key] = interval
        actual.setdefault((b, a), {})[key] = reverse(interval)
        names.update((a, b))
    if len(names) != 5 or len(actual) != 20 or any(set(values) != keys for values in actual.values()):
        raise ValueError("Incomplete five-candidate table")
    original = {pair: total(values.values()) for pair, values in actual.items()}

    def unique_first(pool):
        def precedes(a, b):
            lo, hi = original[a, b]
            return hi < 0 or (lo == hi == 0 and a < b)
        best = [a for a in pool if all(precedes(a, b) for b in pool if a != b)]
        if len(best) != 1:
            raise ValueError("Dense enclosures do not determine the registered ordering")
        return best[0]

    incumbent = unique_first(names)
    rival = unique_first(names - {incumbent})
    alternative = {}
    hash_pattern = re.compile("[0-9a-f]{64}")
    for r in csv_rows(files["fp32-witness.csv"]):
        key = row_key(r)
        if key in alternative or key not in keys:
            raise ValueError("Duplicate or unselected witness position")
        for column in ("original_f32_sha256", "alternative_f32_sha256", "packet_sha256"):
            if not hash_pattern.fullmatch(r[column]):
                raise ValueError(f"Malformed {column} at {key}")
        lo, hi = float(r["gap_lower"]), float(r["gap_upper"])
        point_gap = float(r[incumbent]) - float(r[rival])
        if not lo <= point_gap <= hi:
            raise ValueError(f"The witness scores disagree with the registered direction at {key}")
        alternative[key] = grid_interval(lo, hi)
    if set(alternative) != keys:
        raise ValueError("Incomplete alternative panel")

    actual_pair = actual[incumbent, rival]
    cases_table = []
    for case in cases:
        local_keys = [key for key in rows if key[0] == case]
        actual_case = total(actual_pair[key] for key in local_keys)
        alternative_case = total(alternative[key] for key in local_keys)
        cases_table.append(dict(case=case, original_ticks=actual_case, alternative_ticks=alternative_case,
                                reduction_ticks=alternative_case[0]-actual_case[0]))
    alternative_total = total(alternative.values())
    savings = sorted(cases_table, key=lambda r: (-r["reduction_ticks"], r["case"]))
    opened = [r for r in savings[:MAX_READS] if r["reduction_ticks"] > 0]
    lower = alternative_total[0] - sum(r["reduction_ticks"] for r in opened)
    # Independently test every exact-seven mask. If some reductions are negative,
    # fewer reads can give a smaller bound, so also examine all smaller budgets.
    reductions = [r["reduction_ticks"] for r in cases_table]
    brute = max(sum(subset) for k in range(MAX_READS+1) for subset in combinations(reductions, k))
    if lower != alternative_total[0]-brute:
        raise ArithmeticError("Subset enumeration disagrees with sorted reductions")
    margin = Fraction(lower, denominator) - GAMMA
    competitors = {name: report_interval(original[name, incumbent], denominator)
                   for name in sorted(names - {incumbent})}
    others_excluded = all(Fraction(x["lower_ticks"], denominator) > GAMMA for x in competitors.values())
    return dict(
        input_sha256={n: hashlib.sha256(data).hexdigest() for n, data in files.items()},
        rows=len(rows), cases=len(cases), rows_per_case=8, maximum_opened_cases=MAX_READS,
        subsets_checked=sum(math.comb(len(cases), k) for k in range(MAX_READS+1)),
        direction=f"KL(teacher || {incumbent}) - KL(teacher || {rival})",
        incumbent=incumbent, rival=rival, gamma="1/10000", grid_denominator=GRID,
        original=report_interval(original[incumbent, rival], denominator),
        alternative=report_interval(alternative_total, denominator),
        other_candidates_actual_excess_over_incumbent=competitors,
        minimal_lower_ticks_across_subsets=lower, panel_denominator=denominator,
        minimal_lower_nat_per_token=lower/denominator,
        margin_numerator=margin.numerator, margin_denominator=margin.denominator,
        margin_above_gamma_nat_per_token=float(margin),
        best_opened_cases=[r["case"] for r in opened], per_case=cases_table,
        seven_cannot_certify_incumbent=margin > 0,
        seven_cannot_certify_any_candidate=(margin > 0 and others_excluded),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parents[1]/"results/market")
    parser.add_argument("--out", type=Path, help="Destination JSON; default: seven.json alongside the inputs")
    args = parser.parse_args()
    result = run(args.input)
    destination = args.out or args.input/"seven.json"
    temp = destination.with_name(destination.name+".tmp")
    temp.write_bytes((json.dumps(result, indent=2, allow_nan=False)+"\n").encode("utf-8"))
    temp.replace(destination)
