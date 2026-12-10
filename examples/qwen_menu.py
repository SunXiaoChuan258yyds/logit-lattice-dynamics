"""Replay the opening Qwen example using exact arithmetic and frozen native scores."""
import json
from fractions import Fraction
from itertools import combinations
from pathlib import Path


RECEIPTS = (
    Path(__file__).resolve().parents[1]
    / "research/prospective-audit/selfrun-common-input/external-demand"
    / "natural-menu-audit/gum-replica"
)
REFERENCES = ("control", "rom", "unsloth")
ACTIONS = ("artemis", "importance", "static")
TOLERANCE = Fraction("0.0114")


def excess_rows(losses, menu, references):
    rows = {}
    for reference in references:
        if reference in menu:
            continue
        best = min(losses[reference, action] for action in menu)
        rows[reference] = {action: losses[reference, action] - best for action in menu}
    return rows


def point_choice(rows, menu):
    # An empty compatible set imposes no constraint.
    return min((max((row[a] for row in rows.values()), default=Fraction(0)), a)
               for a in menu)


def main():
    source = json.loads((RECEIPTS / "gum-native.json").read_bytes())
    record, = source["rows"]
    names = source["names"]
    losses = {
        (teacher, action): Fraction(float.fromhex(record["scores"][i][j]))
        for i, teacher in enumerate(names)
        for j, action in enumerate(names) if teacher != action
    }
    print(f"{record['document']} | position {record['position']} | tolerance {float(TOLERANCE)} nat")
    for pair in combinations(ACTIONS, 2):
        value, action = point_choice(excess_rows(losses, pair, REFERENCES), pair)
        print(f"{' / '.join(pair):22s} choose {action:10s}  {float(value):.8f}")

    rows = excess_rows(losses, ACTIONS, REFERENCES)
    triple, choice = point_choice(rows, ACTIONS)
    print(f"Triple: best fixed file is {choice} with worst excess {float(triple):.8f}")

    certificate = json.loads((RECEIPTS / "gum-decisions.json").read_bytes())
    solution = certificate["units"][0]["mixed"]["full"]
    lottery = {a: Fraction(solution["action_lottery"][a]) for a in ACTIONS}
    prior = {t: Fraction(solution["teacher_prior"][t]) for t in REFERENCES}
    assert sum(lottery.values()) == sum(prior.values()) == 1
    assert min(*lottery.values(), *prior.values()) >= 0
    upper = max(sum(lottery[a] * row[a] for a in ACTIONS) for row in rows.values())
    lower = min(sum(prior[t] * rows[t][a] for t in REFERENCES) for a in ACTIONS)
    assert lower == upper < TOLERANCE
    print("Lottery:", ", ".join(f"{a} {float(q):.8f}" for a, q in lottery.items()))
    print(f"Worst expected excess = dual lower bound = {float(upper):.8f}")

    # Each row excess changes by at most twice the entrywise error.
    for teachers, radius in [(REFERENCES, Fraction("0.00067")), (names, Fraction("0.00018"))]:
        binary = max(point_choice(excess_rows(losses, p, teachers), p)[0]
                     for p in combinations(names, 2))
        full, _ = point_choice(excess_rows(losses, ACTIONS, teachers), ACTIONS)
        assert binary + 2 * radius <= TOLERANCE < full - 2 * radius
        print(f"{len(teachers)} possible references | worst of 15 pairs {float(binary):.8f}"
              f" | triple {float(full):.8f} | certified entrywise radius {float(radius):.5f}")


if __name__ == "__main__":
    main()
