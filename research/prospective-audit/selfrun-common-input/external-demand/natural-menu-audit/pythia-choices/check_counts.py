"""Independent directed-margin reconstruction of all question counts."""
import json
from itertools import combinations
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
report = json.loads((root / "results.json").read_text(encoding="utf-8"))
with np.load(root / "losses.npz", allow_pickle=False) as archive:
    cost = archive["loss"]
n, models, _ = cost.shape
gamma = report["gamma"]
eps = report["epsilon"]
cells = {"all":range(8), "under_1b":range(3), "at_least_1b":range(3,8)}
checked = {}
for name, cell in cells.items():
    expected = report["levels"]["question"][name]
    local = {k: [0,0] for k in range(3,8)}
    any_fixed = np.zeros(n, dtype=bool)
    any_interval = np.zeros(n, dtype=bool)
    pair = {}
    global_pair = np.zeros(n)
    global_menu = np.zeros(n)
    margins = {(t,a,b):cost[:,t,a]-cost[:,t,b] for t in cell for a in range(models) for b in range(models) if a != b}
    for size in range(2,8):
        for menu in combinations(range(models),size):
            teachers = [t for t in cell if t not in menu]
            if not teachers:
                continue
            choices = []
            for a in menu:
                edges = [margins[t,a,b] for t in teachers for b in menu if a != b]
                choices.append(np.maximum(0, np.maximum.reduce(edges)))
            r = np.minimum.reduce(choices)
            global_menu = np.maximum(global_menu,r)
            if size == 2:
                pair[menu] = r
                global_pair = np.maximum(global_pair,r)
                continue
            lower = np.maximum.reduce([pair[p] for p in combinations(menu,2)])
            fixed = (lower < gamma-eps) & (r > gamma+eps)
            interval = r-lower > eps
            local[size][0] += int(fixed.sum())
            local[size][1] += int(interval.sum())
            any_fixed |= fixed
            any_interval |= interval
    assert int(any_fixed.sum()) == expected["units_with_fixed"]
    assert int(any_interval.sum()) == expected["units_with_interval"]
    assert int((global_menu-global_pair > eps).sum()) == expected["global_strict_gap_units"]
    for size, pair_counts in local.items():
        row = expected["counts"][str(size)]
        assert pair_counts == [row["fixed"],row["positive_interval"]]
    checked[name] = {"questions":n, "fixed_menu_counts_by_size_and_sensitivity":local,
                     "questions_with_sensitivity_interval":int(any_interval.sum()), "global_gap_questions":int((global_menu-global_pair>eps).sum())}
(root / "count-check.json").write_text(json.dumps(checked,indent=2)+"\n", encoding="utf-8")
print("Verified all three cells on", n, "individual questions.")
