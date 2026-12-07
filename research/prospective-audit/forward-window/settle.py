"""Score predictions from the locked release menus against the separate dense audit."""
from collections import Counter
from fractions import Fraction
import math

GAMMA = Fraction(1, 10000)
WIDTHS = ("4", "6", "8", "12", "16")
METHODS = ("certified", "fallback", "qeval128", "matched_qeval", "midpoint", "full_point")


def classify(interval):
    lo, hi = interval
    if not (math.isfinite(lo) and math.isfinite(hi) and 0 <= lo <= hi):
        raise ValueError("Invalid regret interval")
    if lo > GAMMA:
        return "material_error"
    if hi <= GAMMA:
        return "within_tolerance"
    return "unresolved_at_threshold"


def score_menu(prediction, observed, labels=None):
    if prediction["status"] != "ok":
        return {"status": "capture_failed", "names": prediction["names"], "failures": prediction["failures"],
                "metadata": prediction.get("metadata", {}), "tiers": prediction["tiers"]}
    names = prediction["names"]
    bounds = observed["regret_intervals"]
    if len(names) != len(set(names)) or set(names) != set(bounds):
        raise ValueError("The locked menu and observed menu disagree")
    outcomes = {n: classify(bounds[n]) for n in names}

    def decision(candidate):
        if candidate is None:
            return "no_choice"
        if candidate not in outcomes:
            raise ValueError("An action selected a candidate outside its menu")
        return outcomes[candidate]

    def measured(candidate):
        if candidate is None or labels is None:
            return None
        obs = labels[candidate]
        return {k: obs[k] for k in ("mean_kl", "mean_nll", "hits", "n_labels")}

    tiers = {}
    for width in WIDTHS:
        stage = prediction["tiers"][width]
        actions = stage["actions"]
        if not {"certified", "qeval128", "matched_qeval", "midpoint", "full_point", "fallback"} <= set(actions):
            raise ValueError("A registered point method or fallback is missing")
        if any(not 0 <= stage["bytes"][k] <= stage["cap_bytes"] for k in actions):
            raise ValueError("Teacher bytes exceed the registered ceiling")
        trace = prediction.get("operational", {}).get("stages", {}).get(str(stage.get("certificate_stage")))
        timing = None if trace is None else {k: trace[k] for k in ("wall_seconds", "cpu_seconds")}
        if timing is not None and any(not math.isfinite(v) or v < 0 for v in timing.values()):
            raise ValueError("Invalid operational certificate timing")
        tiers[width] = {"actions": actions, "outcomes": {k: decision(n) for k, n in actions.items()},
                        "measured": {k: measured(n) for k, n in actions.items()},
                        "bytes": stage["bytes"], "cap_bytes": stage["cap_bytes"],
                        "action_status": stage["action_status"], "certificate_reader_time": timing}
    return {"status": "ok", "names": names, "regret_intervals": bounds,
            "candidate_outcomes": outcomes, "metadata": prediction["metadata"],
            "metadata_outcomes": {k: decision(n) for k, n in prediction["metadata"].items()},
            "metadata_measured": {k: measured(n) for k, n in prediction["metadata"].items()},
            "tiers": tiers}


def paired_costs(rows):
    """Per-menu teacher-byte bills, comparing only choices actually made on both sides."""
    result = {}
    for width in WIDTHS:
        records = {}
        for method in ("certified", "fallback"):
            for point in ("qeval128", "matched_qeval", "midpoint", "full_point"):
                common = [r["tiers"][width] for r in rows if r["status"] == "ok"
                          and all(r["tiers"][width]["actions"][k] is not None for k in (method, point))]
                records[method + "_vs_" + point] = {
                    "matched_choices": len(common), "all_slots": len(rows),
                    "teacher_bytes": {k: sum(s["bytes"][k] for s in common) for k in (method, point)}}
        result[width] = records
    return result


def all_attempt_costs(rows):
    """Include paid reads at abstentions. Failed captures never start a teacher reader."""
    result = {}
    for width in WIDTHS:
        stages = [row["tiers"][width] for row in rows if row["status"] == "ok"]
        totals = {}
        for method in METHODS:
            choices = sum(stage["actions"][method] is not None for stage in stages)
            spent = sum(stage["bytes"][method] for stage in stages)
            totals[method] = {
                "all_slots": len(rows), "capture_failed": len(rows) - len(stages),
                "released_choices": choices,
                "abstentions": sum(stage["action_status"][method] == "abstained" for stage in stages),
                "over_cap": sum(stage["action_status"][method] == "over_cap" for stage in stages),
                "all_attempt_teacher_bytes": spent,
                "teacher_bytes_per_released_choice": spent / choices if choices else None,
            }
        clock = [stage.get("certificate_reader_time") for stage in stages]
        measured = [item for item in clock if item is not None]
        result[width] = {"methods": totals, "certificate_reader_time": {
            "menus_with_reader_started": len(stages), "menus_with_time": len(measured),
            **{k: math.fsum(item[k] for item in measured) if len(measured) == len(clock) else None
               for k in ("wall_seconds", "cpu_seconds")}}}
    return result


def metadata_competition(rows):
    """Count coverage by choices, retaining unresolved error indicators for each policy."""
    methods = set.intersection(*(set(row.get("metadata", {})) for row in rows))
    intervals = {}
    for method in sorted(methods):
        if any(row["metadata"][method] is None for row in rows):
            continue
        outcomes = [row["metadata_outcomes"][method] if row["status"] == "ok" else "capture_failed"
                    for row in rows]
        low = outcomes.count("material_error")
        high = len(outcomes) - outcomes.count("within_tolerance")
        intervals[method] = [low, high]
    if not intervals:
        return {}, [], []
    # A lower bound above some competitor's upper bound rules a policy out.
    # Overlap can retain extra competitors, but cannot eliminate the actual best policy.
    smallest_upper = min(hi for lo, hi in intervals.values())
    possible = [m for m, (lo, hi) in intervals.items() if lo <= smallest_upper]
    certain = [m for m, (lo, hi) in intervals.items()
               if all(hi <= bounds[0] for n, bounds in intervals.items() if m != n)]
    return intervals, possible, certain


def downstream(rows, primary_ids, labels, policy):
    indices = [i for i, row in enumerate(rows) if row["status"] == "ok"
               and row["tiers"]["16"]["actions"][policy] is not None
               and row["tiers"]["16"]["actions"]["qeval128"] is not None]
    if not indices:
        return {"matched_choices": 0, "all_slots": 4, "passed_on_matched_choices": None}
    covered = set.intersection(*(set(rows[i]["metadata"]) for i in indices))
    policies = {m: [rows[i]["metadata"][m] for i in indices] for m in sorted(covered)
                if all(rows[i]["metadata"][m] is not None for i in indices)}
    metadata = list(policies)
    for m in (policy, "qeval128"):
        policies[m] = [rows[i]["tiers"]["16"]["actions"][m] for i in indices]
    measures = {}
    for m, picks in policies.items():
        vals = [labels[primary_ids[i][0]][n] for i, n in zip(indices, picks)]
        measures[m] = {"mean_menu_nll": math.fsum(v["mean_nll"] for v in vals) / len(vals),
                       "total_hits": sum(v["hits"] for v in vals), "label_counts": [v["n_labels"] for v in vals]}
    best = [m for m in metadata if measures[m]["mean_menu_nll"] ==
            min(measures[n]["mean_menu_nll"] for n in metadata)]
    c = measures[policy]
    passed = bool(best) and all(c["mean_menu_nll"] < measures[m]["mean_menu_nll"]
                                and c["total_hits"] >= measures[m]["total_hits"] for m in ["qeval128", *best])
    return {"matched_choices": len(indices), "all_slots": 4, "menus": [primary_ids[i] for i in indices],
            "per_policy": measures, "best_metadata_on_these_menus": best, "passed_on_matched_choices": passed}


def gates(results, primary_ids, labels):
    """Missing, abstained and numerically undecidable menus stay in the four slots."""
    if len(primary_ids) != 4 or len(set(primary_ids)) != 4:
        raise ValueError("Expected four distinct primary triples")
    if Counter(family for family, _ in primary_ids) != {"qwen": 2, "gpt2": 2}:
        raise ValueError("Expected two prospectively fixed triples per checkpoint")
    rows = [results[family][menu] for family, menu in primary_ids]
    if any(len(r["names"]) != 3 for r in rows):
        raise ValueError("A secondary menu was supplied as primary")
    material = "material_error"
    good = "within_tolerance"
    metadata_ranges, competitors, best = metadata_competition(rows)
    metadata_errors = {m: lo if lo == hi else None for m, (lo, hi) in metadata_ranges.items()}
    qualified, strong = [], []
    certified = []
    for key, row in zip(primary_ids, rows):
        if row["status"] != "ok":
            certified.append("capture_failed")
            continue
        top = row["tiers"]["16"]
        o = top["outcomes"]
        certified.append(o["certified"])
        if o["qeval128"] != material or o["certified"] != good:
            continue
        qualified.append(key)
        comparison = [o["matched_qeval"], o["midpoint"]]
        if o["full_point"] == "no_choice":
            if top["action_status"]["full_point"] != "over_cap":
                continue
        else:
            comparison.append(o["full_point"])
        if competitors and all(x == material for x in comparison) and all(
                row["metadata_outcomes"][m] == material for m in competitors):
            strong.append(key)
    released = sum(x in (good, material, "unresolved_at_threshold") for x in certified)
    safe = released >= 3 and all(x in (good, "no_choice", "capture_failed") for x in certified)

    return {"denominator": 4, "certified_releases": released, "certificate_outcomes": certified,
            "excessive_certified": certified.count(material), "fully_covered_metadata_errors": metadata_errors,
            "fully_covered_metadata_error_ranges": metadata_ranges,
            "possible_best_metadata_for_kl": competitors, "best_metadata_for_kl": best,
            "corrections_vs_qeval128": qualified,
            "corrections_vs_all_on_same_triples": strong,
            "repeated_correction_vs_qeval128": safe and len({f for f, _ in qualified}) == 2,
            "repeated_correction_vs_all": safe and len({f for f, _ in strong}) == 2,
            "paired_teacher_bytes": paired_costs(rows),
            "all_attempt_costs": all_attempt_costs(rows),
            "timing_scope": {
                "certificate_reader": "Per-menu qeval read and progressive native read on initialized candidate "
                                      "arrays, candidate partitions and runtime, including abstention work.",
                "point_readers": "Family-wide diagnostic timings include a different set of files.",
                "total_latency_advantage": "not_established",
                "total_acquisition_cost_advantage": "not_established",
            },
            "downstream": {policy: downstream(rows, primary_ids, labels, policy)
                           for policy in ("certified", "fallback")}}
