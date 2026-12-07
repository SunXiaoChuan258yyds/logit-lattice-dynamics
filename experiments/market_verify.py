"""Reconstruct the frozen market audit from its published per-position tables."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np


MARGIN = 0.0001
BUDGETS = (0, 5, 10, 15, 21)
RANDOM_SEED = 20261208
RANDOM_ORDERS = 1000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(actual, published, context):
    if not math.isclose(float(actual), float(published), rel_tol=5e-10, abs_tol=5e-12):
        raise ValueError(f"{context}: independently obtained {actual}, table gives {published}")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
                f"invalid header in {path}")
        records = list(reader)
    require(records, f"empty table {path}")
    return records


def mean(values):
    return math.fsum(values) / len(values)


def residual_bounds(chosen, actual, lower, upper):
    # Rebuild from unopened and opened records on every call, independently
    # of the scorer's running interval update or previous transcript.
    selected = np.zeros(len(actual), dtype=bool)
    selected[chosen] = True
    exact_part = actual[selected].sum(axis=0)
    lo = (exact_part + lower[~selected].sum(axis=0)) / len(actual)
    hi = (exact_part + upper[~selected].sum(axis=0)) / len(actual)
    return lo, hi


def history(cases, models, incumbent, actual, lower, upper, order=None):
    """For each budget record unconditional certificates and the next replay."""
    incumbent_idx = models.index(incumbent)
    chosen = []
    result = []
    for budget in range(len(cases) + 1):
        lo, hi = residual_bounds(chosen, actual, lower, upper)
        worst = hi.max(axis=1)
        certified = sorted(models[i] for i, value in enumerate(worst) if value <= MARGIN)
        rivals = [i for i in range(len(models)) if i != incumbent_idx]
        rival = min(rivals, key=lambda i: (-float(hi[incumbent_idx, i]), models[i]))
        available = [i for i in range(len(cases)) if i not in chosen]
        next_case = None
        if available:
            if order is None:
                widths = upper[:, incumbent_idx, rival] - lower[:, incumbent_idx, rival]
                next_case = min(available, key=lambda i: (-float(widths[i]), cases[i]))
            else:
                next_case = int(order[budget])
                require(next_case in available, "invalid random permutation")
        result.append({
            "budget": budget, "lo": lo, "hi": hi, "certified": certified,
            "incumbent_upper": float(worst[incumbent_idx]), "rival": models[rival],
            "next_case": cases[next_case] if next_case is not None else None,
        })
        if next_case is not None:
            chosen.append(next_case)
    return result


def first_read(trace, candidate=None):
    for state in trace:
        choices = state["certified"]
        if choices and (candidate is None or candidate in choices):
            return state["budget"]
    return None


METHODS = ("dense", "uniform512", "grouped512", "uniform32768", "grouped32768")


def position_key(row):
    position = int(row["position"])
    require(position >= 0, f"negative evaluation position in {row}")
    return row["case"], position


def number(row, column):
    value = float(row[column])
    require(math.isfinite(value), f"nonfinite {column} in {row}")
    return value


def signed_bit(raw):
    if raw.lower() in ("true", "false"):
        return int(raw.lower() == "true")
    val = float(raw)
    require(val in (0, 1), f"invalid top-1 indicator {raw}")
    return int(val)


def load_panel(directory):
    models = sorted(set(json.loads(Path(__file__).with_name("market_sources.json")
                                   .read_text(encoding="utf-8"))["models"]) - {"control"})
    scores = defaultdict(dict)
    groups = {}
    strata = {}
    for row in read_csv(directory / "scores.csv"):
        key = position_key(row)
        case, pos = key
        model = row["candidate"]
        require(model in models and model not in scores[key], f"unexpected score {key} {model}")
        groups[case] = "wiki" if case.startswith("wiki2_r") else "authored"
        slot = int(row["stratum"])
        require(0 <= slot < 8 and strata.setdefault(key, slot) == slot, f"inconsistent position stratum {key}")
        scores[key][model] = [number(row, method) for method in METHODS]
        require(min(scores[key][model]) >= -2e-11, f"negative KL {key} {model}")
    cases = sorted(groups)
    keys = sorted(scores)
    require(len(models) == 5 and len(cases) == 21 and len(keys) == 168, "panel dimensions")
    require(sorted(Counter(groups.values()).values()) == [10, 11], "expected 10 and 11 cases by stratum")
    wiki_groups = {groups[case] for case in cases if case.startswith("wiki2_r")}
    other_groups = {groups[case] for case in cases if not case.startswith("wiki2_r")}
    require(len(wiki_groups) == len(other_groups) == 1 and wiki_groups != other_groups,
            "case strata disagree with published benchmark categories")
    require(sum(case.startswith("wiki2_r") for case in cases) == 10, "count of WikiText cases")
    require(all(value == 8 for value in Counter(case for case, _ in keys).values()),
            "each case must contribute eight positions")
    for case in cases:
        require([strata[k] for k in keys if k[0] == case] == list(range(8)), f"stratum order in {case}")
    require(all(set(scores[key]) == set(models) for key in keys), "missing scores at a position")

    key_index = {key: i for i, key in enumerate(keys)}
    score = np.array([[scores[key][model] for model in models] for key in keys])
    bounds = np.full((len(keys), len(models), len(models), 2), np.nan)
    for i in range(len(models)):
        bounds[:, i, i, :] = 0
    pairs = set()
    contrasts = np.zeros((len(keys), len(models), len(models), len(METHODS)))
    for row in read_csv(directory / "contrasts.csv"):
        key = position_key(row)
        require(key in key_index and int(row["stratum"]) == strata[key], f"invalid pair key {key}")
        i, j = models.index(row["a"]), models.index(row["b"])
        marker = (key, min(i, j), max(i, j))
        require(i != j and marker not in pairs, f"duplicate or diagonal pair {marker}")
        pairs.add(marker)
        k = key_index[key]
        for m, method in enumerate(METHODS):
            gap = number(row, method)
            compare(score[k, i, m] - score[k, j, m], gap, f"{key} {models[i]}-{models[j]} {method}")
            contrasts[k, i, j, m], contrasts[k, j, i, m] = gap, -gap
        lo, hi = number(row, "lower"), number(row, "upper")
        dense = score[k, i, 0] - score[k, j, 0]
        require(lo <= hi and lo-5e-12 <= dense <= hi+5e-12,
                f"dense difference {dense} outside [{lo},{hi}] at {marker}")
        bounds[k, i, j] = (lo, hi)
        bounds[k, j, i] = (-hi, -lo)
    require(np.isfinite(bounds).all(), "incomplete pair bounds")

    control = {}
    for row in read_csv(directory / "control.csv"):
        key = position_key(row)
        require(key in key_index and key not in control and int(row["stratum"]) == strata[key],
                f"unexpected control {key}")
        kl = number(row, "kl")
        require(kl >= -2e-11, f"negative control KL {key}")
        control[key] = (kl, signed_bit(row["top1_match"]))
    require(set(control) == set(keys), "incomplete control panel")

    # Cross-check both the case-balanced and the position-balanced pair means
    # in all three reported populations, for every reader and candidate pair.
    case_rows = {case: [k for k, (name, _) in enumerate(keys) if case == name] for case in cases}
    populations = {"panel": cases, **{s: [c for c in cases if groups[c] == s]
                                    for s in set(groups.values())}}
    summaries = {}
    for name, members in populations.items():
        rows = [k for case in members for k in case_rows[case]]
        av = np.array([[mean([score[k, i, m] for k in rows]) for m in range(len(METHODS))]
                       for i in range(len(models))])
        for i, j in combinations(range(len(models)), 2):
            for m, method in enumerate(METHODS):
                case_balanced = mean([mean([contrasts[k, i, j, m] for k in case_rows[c]]) for c in members])
                compare(case_balanced, av[i, m] - av[j, m], f"{name} mean {models[i]}-{models[j]} {method}")
        summaries[name] = {method: {model: float(av[i, m]) for i, model in enumerate(models)}
                           for m, method in enumerate(METHODS)}

    exact = score[:, :, 0, None] - score[:, None, :, 0]
    actual = np.array([exact[case_rows[c]].mean(axis=0) for c in cases])
    reduced = np.array([bounds[case_rows[c]].mean(axis=0) for c in cases])
    control_stats = {
        "kl": mean([control[key][0] for key in keys]),
        "top1_agreement": mean([control[key][1] for key in keys]),
        "max_case_mean_kl": max(mean([control[keys[k]][0] for k in case_rows[c]]) for c in cases),
    }
    control_stats["alignment_guard"] = control_stats["kl"] < .002 and control_stats["top1_agreement"] >= .90
    return cases, models, summaries, actual, reduced[..., 0], reduced[..., 1], control_stats


def half_totals(observed, covered):
    # Index each subset by its binary mask, with bit i indicating a replay
    # of case i. Track the sum of observed or covered contributions directly.
    totals = np.zeros((1, observed.shape[1]))
    counts = np.zeros(1, dtype=int)
    for actual_row, upper_row in zip(observed, covered):
        totals = np.concatenate((totals + upper_row, totals + actual_row))
        counts = np.concatenate((counts, counts + 1))
    return totals, counts


def smallest_certificate(actual, upper):
    """Examine all 2^21 sets using two half-panel tables and bounded storage."""
    n = len(actual)
    mid = n // 2
    best = n + 1
    # Each candidate is a separate possible certificate on the same case set.
    for i in range(actual.shape[1]):
        if np.max(actual[:, i, :].mean(axis=0)) > MARGIN:
            continue
        left, lc = half_totals(actual[:mid, i], upper[:mid, i])
        right, rc = half_totals(actual[mid:, i], upper[mid:, i])
        for start in range(0, len(left), 32):
            totals = left[start:start+32, None, :] + right[None, :, :]
            ok = np.max(totals, axis=2) <= n * MARGIN
            if np.any(ok):
                counts = lc[start:start+32, None] + rc[None, :]
                best = min(best, int(counts[ok].min()))
    require(best <= n, "no certificate with all records revealed")
    return best



def verify_outward(directory, record, cases, models, incumbent):
    scale = 1 << 40
    denominator = 8 * len(cases) * scale

    def fetch(name):
        result = np.zeros((len(cases), len(models), len(models)), dtype=np.int64)
        keys = set()
        for row in read_csv(directory / name):
            i, j = models.index(row["a"]), models.index(row["b"])
            case = cases.index(row["case"])
            slot = int(row["stratum"])
            key = position_key(row), slot, min(i,j), max(i,j)
            require(i != j and 0 <= slot < 8 and key not in keys, f"outward duplicate {key}")
            keys.add(key)
            low, high = number(row,"lower"), number(row,"upper")
            require(-4096 <= low <= high <= 4096, f"outward bounds {key}")
            for a,b,bound in ((i,j,high),(j,i,-low)):
                num, den = bound.as_integer_ratio()
                result[case,a,b] += -((-num * scale) // den)
        return result, keys

    outer, keys = fetch("contrasts.csv")
    opened, obs = fetch("opened-bounds.csv")
    require(obs == keys and len(keys) == 1680, "outward row alignment")
    revealed = np.minimum(opened, outer)
    threshold = denominator // 10000
    require(record["denominator"] == denominator and record["threshold_ticks"] == threshold,
            "outward normalization")
    require(len(record["trajectory"]) == len(cases) + 1, "outward trajectory length")
    chosen = np.zeros(len(cases), dtype=bool)
    g = models.index(incumbent)
    order = []
    first = None
    for k, state in enumerate(record["trajectory"]):
        total = np.where(chosen[:,None,None], revealed, outer).sum(axis=0)
        maxima = total.max(axis=1)
        arg = min(range(len(models)), key=lambda i:(int(maxima[i]), models[i]))
        best = int(maxima[arg])
        if first is None and best <= threshold:
            first = k
        require(state["reads"] == k and state["upper_ticks"] == best and state["candidate"] == models[arg],
                f"outward minimax certificate at budget {k}")
        compare(best / denominator, state["upper_regret"], f"outward scaled value at budget {k}")
        signs = sum(min(int(total[i,j]),int(total[j,i])) < 0 for i,j in combinations(range(len(models)),2))
        winner = any(all(total[i,j] < 0 for j in range(len(models)) if i != j) for i in range(len(models)))
        require(state["signs"] == signs and state["strict_best"] == winner, f"outward sign count at {k}")
        if k < len(cases):
            rival=min((i for i in range(len(models)) if g != i),key=lambda i:(-int(total[g,i]),models[i]))
            selected=min(np.flatnonzero(~chosen),
                         key=lambda i:(-int(outer[i,g,rival]+outer[i,rival,g]),cases[i]))
            chosen[selected] = True
            order.append(cases[selected])
    require(order == record["greedy_order"] and first == record["greedy_certificate"],
            "outward order or first certificate")
    require(len(record["random_first"]) == RANDOM_ORDERS, "outward random order count")
    init = outer.sum(axis=0)
    rng = np.random.Generator(np.random.PCG64(RANDOM_SEED))
    for i, expected in enumerate(record["random_first"]):
        shuffled = rng.permutation(len(cases))
        path = np.vstack((init[None,:,:], init+(revealed[shuffled]-outer[shuffled]).cumsum(axis=0)))
        certified = np.flatnonzero(path.max(axis=2).min(axis=1) <= threshold)
        require(len(certified) > 0 and int(certified[0]) == expected, f"outward random history {i}")
    return {"denominator":denominator, "threshold_ticks":threshold, "greedy_certificate":first,
            "random_histories":RANDOM_ORDERS}


def verify(directory):
    cases, models, means, actual, lower, upper, controls = load_panel(directory)
    decision = json.loads((directory / "decision.json").read_text(encoding="utf-8-sig"))
    require(set(decision["winners"]) == set(METHODS), "unexpected decision methods")
    winners = {}
    dense = means["panel"]["dense"]
    for method in METHODS:
        values = means["panel"][method]
        winner = min(models, key=lambda name: (values[name], name))
        regret = dense[winner] - min(dense.values())
        published = decision["winners"][method]
        require(winner == published["candidate"], f"{method} winner {winner} != {published['candidate']}")
        compare(regret, published["regret"], f"{method} regret")
        winners[method] = winner

    incumbent = winners["uniform512"]
    for group, book in decision.get("subgroups", {}).items():
        for method in METHODS:
            independent = means[group][method]
            selected = min(models, key=lambda name: (independent[name], name))
            require(selected == book["winners"][method]["candidate"], f"{group} {method} winner")
            regret = means[group]["dense"][selected] - min(means[group]["dense"].values())
            compare(regret, book["winners"][method]["regret"], f"{group} {method} regret")
            for model in models:
                compare(independent[model], book["mean_scores"][model][method], f"{group} {model} {method}")
    if "control" in decision:
        published = decision["control"]
        for key, field in (("kl", "mean_kl"), ("top1_agreement", "top1_agreement"),
                           ("max_case_mean_kl", "max_case_mean")):
            compare(controls[key], published[field], f"control {field}")
        require(controls["alignment_guard"] == published["passed"], "control alignment guard")
    greedy = history(cases, models, incumbent, actual, lower, upper)
    audit = decision["audit"]
    order = [state["next_case"] for state in greedy[:-1]]
    require(order == audit["greedy_order"], f"greedy order {order} != {audit['greedy_order']}")
    greedy_first = first_read(greedy)
    require(greedy_first == audit["greedy_certificate"], f"greedy first certificate at {greedy_first}")
    if "trajectory" in audit:
        require(len(audit["trajectory"]) == len(greedy), "greedy trajectory length")
        dense_winner = models.index(winners["dense"])
        dense_scores = np.array([dense[model] for model in models])
        for state, record in zip(greedy, audit["trajectory"]):
            up = state["hi"]
            regret = up.max(axis=1)
            pairs = list(combinations(range(len(models)), 2))
            strict_pairs = [(i, j) for i, j in pairs if up[i, j] < 0 or up[j, i] < 0]
            material = sum(abs(dense_scores[i] - dense_scores[j]) >= MARGIN for i, j in strict_pairs)
            require(record["reads"] == state["budget"], "greedy checkpoint identity")
            compare(regret.min(), record["upper_regret"], "greedy minimum upper regret")
            compare(regret[models.index(record["best_certified_upper"])], regret.min(),
                    "greedy candidate with smallest upper regret")
            compare((up - state["lo"]).max(), record["max_width"], "greedy maximum width")
            require(len(strict_pairs) == record["certified_signs"], f"strict signs at {state['budget']}")
            require(material == record["certified_material_signs"], f"material signs at {state['budget']}")
            strict_win = all(up[dense_winner, j] < 0 for j in range(len(models)) if j != dense_winner)
            require(strict_win == record["strict_winner_certified"], f"strict winner at {state['budget']}")
    rng = np.random.Generator(np.random.PCG64(RANDOM_SEED))
    counts = [first_read(history(cases, models, incumbent, actual, lower, upper, rng.permutation(len(cases))))
              for _ in range(RANDOM_ORDERS)]
    require(len(counts) == len(audit["random_first"]), "random history count")
    for index, (value, published) in enumerate(zip(counts, audit["random_first"])):
        require(value == published, f"random permutation {index}: first={value}, published={published}")
    minimum = smallest_certificate(actual, upper)
    if "min_read_gamma" in audit:
        require(minimum == audit["min_read_gamma"], f"minimum certificate needs {minimum} case(s)")

    outward = verify_outward(directory,audit["outward"],cases,models,incumbent) if "outward" in audit else None
    return {
        "cases": len(cases), "models": models, "mean_scores": means, "control": controls, "outward": outward,
        "winners": winners, "greedy_order": order, "greedy_certificate": greedy_first,
        "random_count_by_first_read": dict(sorted(Counter(counts).items())),
        "min_read_gamma": minimum,
        "checkpoints": [
            {"budget": state["budget"], "max_incumbent_upper": state["incumbent_upper"],
             "certified": state["certified"]} for state in greedy if state["budget"] in BUDGETS
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", "--results", type=Path, default=Path("results/market"),
                        help="directory containing the three position tables and decision.json")
    parser.add_argument("--output", type=Path, help="optional path for the verification summary")
    args = parser.parse_args()
    report = json.dumps(verify(args.root), indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
