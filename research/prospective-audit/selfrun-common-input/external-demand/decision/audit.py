"""Exact small-design audit of paired cache predictions. Uses only the standard library."""
import argparse
import hashlib
import itertools
import json
from fractions import Fraction
from math import comb
from pathlib import Path


def gap(marks, groups):
    return sum(weight * (int(all(marks[i][0] for i in group))
                         - int(all(marks[i][1] for i in group))) for group, weight in groups)


def loss(edited, prepared):
    return sum(weight * (int(full_a and not edited.isdisjoint(group))
                         + int(bool(missing_b) and missing_b <= edited))
               for group, weight, full_a, missing_b in prepared)


def prepare(marks, groups):
    return [(group, weight, all(marks[i][0] for i in group),
             frozenset(i for i in group if not marks[i][1])) for group, weight in groups]


def radius(marks, groups, threshold, budget):
    start = gap(marks, groups)
    prepared = prepare(marks, groups)
    possible = tuple(i for i, mark in enumerate(marks) if mark != (False, True))
    if start <= threshold:
        return {"status": "forecast fails threshold", "radius": 0}
    if start - loss(frozenset(possible), prepared) > threshold:
        return {"status": "whole uncertainty class clears threshold", "radius": None}
    for size in range(1, min(len(possible), budget) + 1):
        for indices in itertools.combinations(possible, size):
            if start - loss(frozenset(indices), prepared) <= threshold:
                return {"status": "sharp", "radius": size, "witness": indices}
    return {"status": "search cap reached", "proved_lower_bound": budget + 1}


def uniform_minimum(total, radius_value, drift, alpha):
    discrepancy = max(0, radius_value - drift)
    if discrepancy == 0:
        return None
    for n in range(total + 1):
        risk = Fraction(comb(total - discrepancy, n), comb(total, n))
        if risk <= alpha:
            return n
    raise AssertionError("A census must detect a discrepancy")


def historical():
    filename = Path(__file__).resolve().parents[2] / "heldout-layout" / "lfm350-forecast.json"
    data = filename.read_bytes()
    expected = "a75850fb9faa7ea3bc95cbe2f8040e9c2737889b3f9223da03a660899d6ba3e2"
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise ValueError("Archived historical input hash does not match")
    menus = json.loads(data)["scopes"]["rfc"]["decisions"]
    marks = [(bool(menus[k]["eligible"]["bitmapmix.avx2"]),
              bool(menus[k]["eligible"]["bitmap.avx2"])) for k in sorted(menus)]
    groups = [(frozenset(range(len(marks))), Fraction(1))]
    assert len(marks) == 84 and sum(a for a, b in marks) == 84 and sum(b for a, b in marks) == 76
    tbl = prepare(marks, groups)
    assert all(loss(frozenset({i}), tbl) == 1 for i in range(84))
    return {"historical_forecast_sha256": digest, "requests": 1, "menus": len(marks),
            "mixed_alone_clears_whole_batch": bool(gap(marks, groups)),
            "singletons_erasing_strict_advantage": len(marks),
            "radius": radius(marks, groups, Fraction(0), 1)["radius"],
            "critical_n_at_5pct_shift_0": uniform_minimum(84, 1, 0, Fraction(1, 20)),
            "critical_n_at_5pct_shift_1": uniform_minimum(84, 1, 1, Fraction(1, 20))}


def check_identity():
    groups = [(frozenset(g), Fraction(j + 1, 6))
              for j, g in enumerate(((0, 1), (1, 2), (0, 1, 2)))]
    alphabet = tuple(itertools.product((False, True), repeat=2))
    n = 0
    for marks in itertools.product(alphabet, repeat=3):
        prepared = prepare(marks, groups)
        initial = gap(marks, groups)
        for targets in itertools.product(alphabet, repeat=3):
            edited = frozenset(i for i in range(3) if targets[i] != marks[i])
            worst = [(False, True) if i in edited else marks[i] for i in range(3)]
            assert initial - gap(worst, groups) == loss(edited, prepared)
            assert gap(worst, groups) <= gap(targets, groups)
            n += 1
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path)
    parser.add_argument("--max-edits", type=int, default=2)
    args = parser.parse_args()
    if args.design is None:
        output = {**historical(), "exhaustive_three_menu_checks": check_identity()}
    else:
        design = json.loads(args.design.read_text(encoding="utf8"))
        names = {"A": (True, False), "B": (False, True), "both": (True, True),
                 "neither": (False, False)}
        marks = [names[mark] for mark in design["proxy"]]
        groups = [(frozenset(r["menus"]), Fraction(str(r["weight"]))) for r in design["requests"]]
        delta = Fraction(str(design["alpha"]))
        drift = design["drift"]
        if not marks or not groups or not 0 < delta < 1 or not isinstance(drift, int) or drift < 0:
            raise ValueError("Require menus, requests, 0<alpha<1 and nonnegative integer drift")
        if args.max_edits < 0 or any(not g or w < 0 or any(type(i) is not int or
                                      not 0 <= i < len(marks) for i in g) for g, w in groups):
            raise ValueError("Invalid request, weight or search cap")
        result = radius(marks, groups, Fraction(str(design["threshold"])), args.max_edits)
        output = {"forecast_gross_savings": str(gap(marks, groups)), **result}
        if result["status"] == "sharp":
            output["critical_uniform_n"] = uniform_minimum(len(marks), result["radius"], drift, delta)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
