"""Recompute the published one-question certificate with the standard library."""
from decimal import Decimal as D, getcontext
from itertools import combinations
import json
from pathlib import Path

getcontext().prec = 60
source = json.loads((Path(__file__).with_name("witness.json")).read_text(encoding="utf-8"))
raw = source["recorded_log_likelihoods"]
menu = source["menu"]
probs = {}
for name, values in raw.items():
    weights = [D.from_float(v).exp() for v in values]
    total = sum(weights)
    probs[name] = [w / total for w in weights]
kl = {(t, a): sum(x * (x / y).ln() for x,y in zip(pt, pa)) for t,pt in probs.items() for a,pa in probs.items()}


def regret(actions):
    teachers = [name for name in raw if name not in actions]
    worst = {a: max((kl[t,a] - min(kl[t,b] for b in actions), t) for t in teachers) for a in actions}
    return min(x for x, _ in worst.values()), worst


pair = max(regret(p)[0] for p in combinations(menu, 2))
full, worst = regret(menu)
assert abs(pair - D(source["pair_verified"])) < D("1e-46")
assert abs(full - D(source["full_verified"])) < D("1e-46")
assert pair < D("0.13") < full
catalogue_pair = max(regret(p)[0] for p in combinations(raw, 2))
catalogue_full = max(regret(m)[0] for size in range(2, len(raw)) for m in combinations(raw, size))
assert catalogue_pair == pair and catalogue_full == full
for p in combinations(menu, 2):
    print(" / ".join(p), regret(p)[0])
print("Full menu", full)
print("All 28 pairs, worst", catalogue_pair)
print("All 246 eligible menus of size at least two, worst", catalogue_full)
for name, (x, teacher) in worst.items():
    print(f"Selecting {name} incurs excess {x} for teacher {teacher}")
