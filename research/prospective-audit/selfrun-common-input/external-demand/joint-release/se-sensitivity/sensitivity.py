"""Replay per-text KL and top-1 gates from the publisher's rounded tables."""
import argparse
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent.parent / "sources/grouped-decisions/fle-measurements.json"
OUTPUT = HERE / "results.json"
BASELINE = ("Unsloth", "UD-IQ4_XS")
OVER_RAM = ("Unsloth", "UD-Q6_K_XL")
STATES = ("pass", "fail", "open")
RULES = ("unknown_correlation", "zero_correlation", "fixed_0.0078")
TOP_LIMIT = Fraction(1, 2)
FIXED_KL = Fraction("0.0078")


def printed_interval(value, upper=None):
    """Closed nearest-rounding envelope for a nonnegative printed quantity."""
    number = Decimal(value)
    half = Fraction(10) ** number.as_tuple().exponent / 2
    lower = max(0, Fraction(number) - half)
    higher = Fraction(number) + half
    return lower, higher if upper is None else min(upper, higher)


def difference(a, b):
    return a[0] - b[1], a[1] - b[0]


def squared_allowances(a, b):
    """Bounds on (2 SE of the difference)^2, with marginal SE intervals a,b."""
    gap = max(0, a[0] - b[1], b[0] - a[1])
    return {
        "unknown_correlation": ((2 * gap) ** 2, (2 * (a[1] + b[1])) ** 2),
        "zero_correlation": (4 * (a[0] ** 2 + b[0] ** 2),
                             4 * (a[1] ** 2 + b[1] ** 2)),
        "fixed_0.0078": (FIXED_KL ** 2, FIXED_KL ** 2),
    }


def classify(kl, top, squared_allowance):
    # A negative degradation always satisfies the nonnegative KL allowance.
    if max(0, kl[1]) ** 2 <= squared_allowance[0] and top[1] <= TOP_LIMIT:
        return "pass"
    if max(0, kl[0]) ** 2 > squared_allowance[1] or top[0] > TOP_LIMIT:
        return "fail"
    return "open"


def read_interval(row, field, text):
    return printed_interval(row[field][text], 100 if field == "top1_percent" else None)


def count(rows):
    summary = {}
    for rule in RULES:
        summary[rule] = {}
        for text in ("E", "W", "K", "all"):
            selected = [r for r in rows if text == "all" or r["text"] == text]
            summary[rule][text] = {state: sum(r["state"][rule] == state for r in selected)
                                   for state in STATES}
    return summary


def analyze(source):
    records = json.loads(source)["records"]
    by_name = {(r["publisher"], r["candidate"]): r for r in records}
    if len(by_name) != 16 or len(records) != 16:
        raise ValueError("Expected 16 distinct publisher/file records")
    baseline = by_name[BASELINE]
    rows = []
    for identity, candidate in by_name.items():
        if identity == BASELINE:
            continue
        for text in "EWK":
            kl = difference(read_interval(candidate, "kl_nat", text),
                            read_interval(baseline, "kl_nat", text))
            top = difference(read_interval(baseline, "top1_percent", text),
                             read_interval(candidate, "top1_percent", text))
            bounds = squared_allowances(read_interval(candidate, "kl_standard_error", text),
                                        read_interval(baseline, "kl_standard_error", text))
            rows.append({
                "publisher": identity[0], "candidate": identity[1], "text": text,
                "exceeds_reported_machine_ram": identity == OVER_RAM,
                "kl_degradation_nat": list(map(str, kl)),
                "top1_degradation_pp": list(map(str, top)),
                "squared_kl_allowance_nat2": {k: list(map(str, v)) for k, v in bounds.items()},
                "state": {k: classify(kl, top, v) for k, v in bounds.items()},
            })
    fitted = [r for r in rows if not r["exceeds_reported_machine_ram"]]
    if len(rows) != 45 or len(fitted) != 42:
        raise ValueError("Unexpected row count or RAM exclusion")
    return {
        "source_sha256": sha256(source).hexdigest(),
        "reference": list(BASELINE),
        "top1_allowance_pp": str(TOP_LIMIT),
        "full_table": count(rows),
        "excluding_publisher_reported_over_ram": count(fitted),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the saved result")
    args = parser.parse_args()
    result = analyze(SOURCE.read_bytes())
    saved = (json.dumps(result, indent=2) + "\n").encode()
    if args.write:
        OUTPUT.write_bytes(saved)
    elif OUTPUT.read_bytes() != saved:
        raise SystemExit("Saved classification differs from the current replay")
    for scope in ("full_table", "excluding_publisher_reported_over_ram"):
        for rule, cells in result[scope].items():
            print(scope, rule, cells)


if __name__ == "__main__":
    main()
