"""Compare every eligible menu, rebuilding teachers on each of its pairs."""
import csv
from itertools import combinations
import json

import numpy as np

from fetch import ROOT, roster

GAMMA = 0.0001
EPS = 1e-12
CELLS = {"all": 255, "under_1b": 7, "at_least_1b": 248}
MENUS = {mask: [i for i in range(8) if mask & (1 << i)] for mask in range(1, 256)}


def risk(matrices, teachers, actions):
    sub = matrices[:, teachers, :][:, :, actions]
    regret = sub - np.min(sub, axis=2, keepdims=True)
    return np.max(regret, axis=1).min(axis=1)


def audit(matrices, labels, cell_name, unit, output):
    cell = CELLS[cell_name]
    legal = [m for m, actions in MENUS.items() if len(actions) >= 2 and cell & ~m]
    risks = {m: risk(matrices, MENUS[cell & ~m], MENUS[m]) for m in legal}
    units = len(labels)
    passes = np.zeros((units, 8), dtype=bool)
    width_seen = np.zeros((units, 8), dtype=bool)
    counts = {str(k): {"tested": 0, "fixed": 0, "positive_interval": 0, "ambiguous_gamma": 0} for k in range(3, 8)}
    greatest = None
    first = None
    sub_billion = None
    all_endpoints = {}
    for mask in legal:
        actions = MENUS[mask]
        k = len(actions)
        if k < 3:
            continue
        pair_cost = np.maximum.reduce([risks[(1 << x) | (1 << y)] for x, y in combinations(actions, 2)])
        full_cost = risks[mask]
        width = full_cost - pair_cost
        positive = width > EPS
        fixed = (pair_cost < GAMMA - EPS) & (full_cost > GAMMA + EPS)
        ambiguous = (abs(full_cost - GAMMA) <= EPS) | (abs(pair_cost - GAMMA) <= EPS)
        passes[:, k] |= fixed
        width_seen[:, k] |= positive
        row = counts[str(k)]
        for name, value in (("tested", units), ("fixed", fixed.sum()), ("positive_interval", positive.sum()), ("ambiguous_gamma", ambiguous.sum())):
            row[name] += int(value)
        if unit == "test":
            all_endpoints[str(mask)] = [float(pair_cost[0]), float(full_cost[0])]
        if mask == 7:
            sub_billion = {"tested": units, "fixed": int(fixed.sum()), "positive_interval": int(positive.sum())}
        def example(i):
            return {"unit": labels[i], "mask": mask, "pair": float(pair_cost[i]), "full": float(full_cost[i]), "width": float(width[i])}
        if np.any(positive):
            best = int(np.argmax(width))
            e = example(best)
            if greatest is None or (-e["width"], e["unit"], mask) < (-greatest["width"], greatest["unit"], greatest["mask"]):
                greatest = e
        for i in np.flatnonzero(fixed):
            e = example(i)
            output.writerow([unit, cell_name, *e["unit"], mask, e["pair"], e["full"]])
            if first is None or (e["unit"], mask) < (first["unit"], first["mask"]):
                first = e
    global_pair = np.maximum.reduce([risks[m] for m in legal if len(MENUS[m]) == 2])
    global_full = np.maximum.reduce(list(risks.values()))
    select = int(np.argmax(global_full - global_pair))
    result = {"units": units, "menus": len(legal), "pairs": sum(len(MENUS[m]) == 2 for m in legal), "counts": counts,
              "units_with_fixed": int(passes.any(axis=1).sum()), "units_with_ternary_fixed": int(passes[:, 3].sum()),
              "units_with_interval": int(width_seen.any(axis=1).sum()), "units_with_ternary_interval": int(width_seen[:, 3].sum()),
              "sub_billion": sub_billion, "widest": greatest, "first_fixed": first,
              "global_strict_gap_units": int(np.sum(global_full - global_pair > EPS)),
              "global_fixed_units": int(np.sum((global_pair < GAMMA-EPS) & (global_full > GAMMA+EPS))),
              "largest_global_gap": {"unit": labels[select], "pair": float(global_pair[select]), "full": float(global_full[select])}}
    if unit == "test":
        result["endpoints"] = all_endpoints
    return result


def main():
    with np.load(ROOT / "losses.npz", allow_pickle=False) as packed:
        question, names, indices = packed["loss"], packed["subject"], packed["row"]
    subjects = sorted(set(names))
    subject = np.stack([question[names == n].mean(axis=0) for n in subjects])
    overall = question.mean(axis=0, keepdims=True)
    levels = [("test", overall, [("all", -1)]), ("subject", subject, [(n, -1) for n in subjects]), ("question", question, [(n, int(i)) for n, i in zip(names, indices)])]
    results = {"sizes": list(roster()), "gamma": GAMMA, "epsilon": EPS, "questions": len(indices), "subjects": len(subjects), "levels": {}}
    with (ROOT / "fixed-witnesses.csv").open("w", encoding="utf-8", newline="") as stream:
        output = csv.writer(stream)
        output.writerow(["level", "cell", "subject", "archive_row_zero_based", "menu_mask", "worst_pair", "full"])
        for name, matrix, labels in levels:
            results["levels"][name] = {cell: audit(matrix, labels, cell, name, output) for cell in CELLS}
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print({name: {cell: result["units_with_fixed"] for cell, result in entries.items()} for name, entries in results["levels"].items()})


if __name__ == "__main__":
    main()
