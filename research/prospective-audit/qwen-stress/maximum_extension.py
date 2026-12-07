"""Blind Qwen maximum-conditioned native certificates, with the original predictions as comparator."""
import argparse
from itertools import combinations
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
MAXIMUM = HERE.parent / "native" / "max_condition"
sys.path.insert(0, str(MAXIMUM))
from score import run as score_visible
from evaluate import CORPUS, GAMMA, NAMES, ROWS, VOCAB, WIDTHS, get_budgets, risk, validate_meta, verify_native_manifest


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metrics(intervals, group):
    pairs = ["/".join(p) for p in combinations(sorted(group), 2)]
    signed = {p: -1 if intervals[p][1] < 0 else int(intervals[p][0] > 0) for p in pairs}
    upper = {n: risk(intervals, n, group) for n in group}
    return {"upper_regret": upper, "guaranteed": sorted(n for n, u in upper.items() if u <= GAMMA),
            "strict": {p: d for p, d in signed.items() if d}, "strict_count": sum(bool(d) for d in signed.values()),
            "sum_interval_widths": math.fsum(intervals[p][1]-intervals[p][0] for p in pairs)}


def stop(passes, caps, singleton=False):
    if singleton:
        return {"first_bits": 0, "censored": False, "four_bit_charge": 0, "added_bytes": 0, "total_native_bytes": 0}
    first = next((w for w in WIDTHS if passes[w]), None)
    used = caps[first if first is not None else 16]
    return {"first_bits": first, "censored": first is None, "four_bit_charge": caps[4],
            "added_bytes": used-caps[4], "total_native_bytes": used}


def summarize(prediction, stages, thresholds):
    active = prediction["primary"]["uniform_incumbent"]
    tracks = ("uniform", "qeval128", "global_uniform_when_feasible")
    caps = {w: stages[str(w)]["bytes"] for w in WIDTHS}
    original = {w: prediction["native"][f"prefix-{w}"] for w in WIDTHS}
    for w in WIDTHS:
        if original[w]["bytes_read"] != caps[w]:
            raise ValueError("Readers consumed different byte budgets")
    metrics_by_group = []
    simultaneous = {track: {"old": [], "new": []} for track in tracks}
    for (budget, group), public in zip(thresholds, prediction["gguf_frontier"]["levels"], strict=True):
        if group != public["feasible"] or budget != public["gguf_budget_bytes"]:
            raise ValueError("Unexpected budget ordering or membership")
        selectors = {k: public["actions"][k]["candidate"] for k in tracks[:2]}
        selectors[tracks[2]] = active if active in group else None
        point_sources = {"uniform": prediction["strict_top512"]["mean_uniform_kl"], "qeval128": prediction["qeval128"]["mean_kl"]}
        if any(min(group, key=lambda n: (scores[n], n)) != selectors[k] for k,scores in point_sources.items()):
            raise ValueError("Inconsistent frozen selector")
        rows = {}
        for w in WIDTHS:
            old_int = original[w]["pair_intervals"]
            new_int = stages[str(w)]["physical_pair_intervals"]
            old, new = metrics(old_int, group), metrics(new_int, group)
            possible = sorted("/".join(pair) for pair in combinations(sorted(group), 2))
            old_width, new_width = old["sum_interval_widths"], new["sum_interval_widths"]
            rows[w] = {"old": old, "new": new,
                       "gained_actions": sorted(set(new["guaranteed"])-set(old["guaranteed"])),
                       "lost_actions": sorted(set(old["guaranteed"])-set(new["guaranteed"])),
                       "strict_pairs_gained": sorted(set(new["strict"])-set(old["strict"])),
                       "strict_pairs_lost": sorted(set(old["strict"])-set(new["strict"])),
                       "changed_certified_sign": [p for p in possible if p in old["strict"] and p in new["strict"] and old["strict"][p] != new["strict"][p]],
                       "outward_endpoints": [p for p in possible if new_int[p][0]<old_int[p][0] or new_int[p][1]>old_int[p][1]],
                       "relative_width_reduction": 1-new_width/old_width if old_width else None}
        first = {}
        for which in ("old", "new"):
            first[which] = {"any": stop({w: bool(rows[w][which]["guaranteed"]) for w in WIDTHS}, caps, len(group)==1)}
            for track, choice in selectors.items():
                if choice is None:
                    first[which][track] = None
                    continue
                success = {w: choice in rows[w][which]["guaranteed"] for w in WIDTHS}
                first[which][track] = stop(success, caps, len(group)==1)
                simultaneous[track][which].append((budget, len(group), success))
        metrics_by_group.append({"gguf_budget_bytes": budget, "feasible": group, "selectors": selectors,
                                 "by_bits": rows, "first_certificate": first})
    all_thresholds = {}
    for track, variants in simultaneous.items():
        result = {}
        for which, values in variants.items():
            joint = {w: all(s[w] for _,_,s in values) for w in WIDTHS}
            result[which] = {"eligible_budgets": [b for b,_,_ in values], "all_thresholds_certified": joint,
                             "first": stop(joint, caps, all(n==1 for _,n,_ in values))}
        all_thresholds[track] = result
    return metrics_by_group, all_thresholds


def calculate(capture, packet_dir, baseline, output):
    frozen_file = HERE / "inputs.json"
    frozen = read(frozen_file)
    meta_file = capture / "meta.json"
    meta = read(meta_file)
    validate_meta(meta, [article["id"] for article in frozen["articles"]])
    pred = read(baseline)
    assert tuple(pred["names"]) == NAMES and pred["valid"] == VOCAB and pred["gamma"] == GAMMA
    assert pred["article_ids"] == [a["id"] for a in frozen["articles"]]
    mh = sha(meta_file)
    assert mh == pred["inputs_sha256"]["meta"]
    assert sha(frozen_file) == meta["manifest_sha256"] == pred["inputs_sha256"]["frozen_inputs"]
    manifest_path = packet_dir / "packet-manifest.json"
    assert sha(manifest_path) == pred["inputs_sha256"]["native_manifest"]
    manifest = verify_native_manifest(manifest_path, mh)
    caps = manifest["cells"][CORPUS]["prefix_bytes"]
    assert all(pred["native"][f"prefix-{w}"]["bytes_read"] == caps[str(w)] for w in WIDTHS)
    support = score_visible(meta_file, capture, packet_dir, None)
    assert support["candidate_sha256"] == pred["inputs_sha256"]["candidates"]
    stages = support["cells"][CORPUS]
    levels, joint = summarize(pred, stages, get_budgets(frozen["models"]))
    # Pair endpoints are stored just once for each depth. All smaller budgets use subsets.
    bounds = {w: {k:s[k] for k in ("bytes","prefix_sha256","eligible_peaks_per_row","physical_pair_intervals")}
              for w,s in stages.items()}
    dependencies = [HERE/"MAXIMUM-EXTENSION.md", HERE/"maximum_extension.py", MAXIMUM/"score.py", MAXIMUM/"peak_support.py"]
    data = {"format": 1, "setting": "Qwen extension after old-family development, sealed before dense scoring",
            "family": support["family"], "corpus": CORPUS, "rows": ROWS, "vocab": VOCAB, "gamma": GAMMA,
            "base_prediction_sha256": sha(baseline), "frozen_input_sha256": sha(frozen_file),
            "candidate_sha256": support["candidate_sha256"], "packet_manifest_sha256": sha(manifest_path),
            "method_sha256": {p.name: sha(p) for p in dependencies},
            "primary_full_library_threshold_bytes": levels[-1]["gguf_budget_bytes"],
            "maximum_pair_bounds_by_bits": bounds, "download_thresholds": levels,
            "simultaneous_threshold_curves": joint}
    encoded = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.read_bytes() != encoded:
        raise FileExistsError("A different prediction is already present")
    if not output.exists():
        with output.open("xb") as stream:
            stream.write(encoded)
    print("maximum_prediction_sha256", sha(output), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("capture","native-packets","base","output"):
        p.add_argument("--"+name, type=Path, required=True)
    a = p.parse_args()
    calculate(a.capture, a.native_packets, a.base, a.output)
