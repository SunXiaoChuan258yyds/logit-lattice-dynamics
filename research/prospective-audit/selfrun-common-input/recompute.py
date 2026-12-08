"""Replay the controlled draws and the complete census from forecast locks and row statistics."""
import argparse
import csv
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "census"))
from menu_code import decode

INITIAL = "e9105ae61c84ff3e64cabda57f84889653f444da"
CENSUS = "459b89df5beba018d9145bf08c0456080bdd40ff"
DENSE = {"dense.json": "55e4dc03cb215a204a60e4eb54911c8106f4af019c8f93013ee64390b4f76d7a",
         "census/dense.json": "24322a21e10775bd95f7f89042161fd00b4136f387a416fc8afc002162567ffe"}
FAMILIES = {"smol135": (30, 8), "qwen05": (24, 5)}
STRATA = ("early", "middle", "late")
CERTS = ("paired", "anchored_midpoint", "separate")
GAMMA = 0.0001
ROWS = range(24)
STATS = HERE / "records/dense-rows.jsonl"
STATS_SHA = "6dab86d32911abe96b2c5e44a893e0e9551295e6ab79220d49068a1bb8769fe7"
LOCKED_FILES = {
    INITIAL: {
        "records/menus.json": "6ae3da3ee4dfdb5f9c660a04bf23a63006bc7d64948f688710d04bcddecb98aa",
        "records/packet-lock.json": "f363df4da172777f5735986d78857b2cbd07cfbef15a663f2067e20cfd70335d",
        "records/qwen05-forecast.json": "5334e31e4bf8b799e7dd516ca3201c0ca1d8bc81d45075a28f95c43b777f61b6",
        "records/smol135-forecast.json": "3ee4ab2755afc2d51fdfa28de0bba21607847b87491626bf1082864b27c2e5fb",
    },
    CENSUS: {
        "census/records/qwen05-forecast.json": "c88796bc14e62ad56e537352dfce5c272ed75c80218fb9af251aeeca11def074",
        "census/records/smol135-forecast.json": "c0dbe00759ad2cf309b3d4ac2b04e9473d432c323628e95a6dca2bc5ba6336bd",
    },
}


def require(condition, issue):
    if not condition:
        raise ValueError(issue)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def locked(relative, commit):
    path = HERE / relative
    require(digest(path) == LOCKED_FILES[commit][relative], f"Forecast-era file differs: {relative}")
    return json.loads(path.read_bytes())


def verify_git():
    prefix = subprocess.check_output(["git", "rev-parse", "--show-prefix"], cwd=HERE).decode("utf8").strip()
    for commit, paths in LOCKED_FILES.items():
        for relative, expected in paths.items():
            obj = commit + ":" + prefix + relative
            raw = subprocess.check_output(["git", "cat-file", "blob", obj], cwd=HERE)
            require(hashlib.sha256(raw).hexdigest() == expected, f"Git object differs: {obj}")


def aliases(family):
    files = locked("records/menus.json", INITIAL)["families"][family]["files"]
    return {role: "block-%02d" % item["promoted_blocks"][0] for role, item in files.items()}


def extract(work, output):
    for name, sha in DENSE.items():
        require(digest(work / name) == sha, f"Revealed source differs: {name}")
    initial, census = (json.loads((work / name).read_bytes()) for name in DENSE)
    require(initial["prediction_commit"] == INITIAL and census["prediction_commit"] == CENSUS, "Forecast binding")
    lines = [{"initial_commit": INITIAL, "census_commit": CENSUS, "sources_sha256": DENSE,
              "candidate_columns": ["kl", "nll", "lower_kl", "upper_kl"]}]
    for family in FAMILIES:
        data = census["families"][family]["candidates"]
        for name, item in sorted(data.items()):
            lines.append({"family": family, "candidate": name,
                          "rows": [[r["kl"], r["nll"], *r["bounds"]] for r in item["rows"]]})
        original = initial["families"][family]["rows"]
        for role, name in aliases(family).items():
            for i, (a, b) in enumerate(zip(original, data[name]["rows"])):
                require(a["row"] == i and a["doc"] == f"doc{i//2+1:02d}"
                        and all(a["scores"][role][k] == b[k] for k in ("kl", "nll")),
                        f"Initial/census rows disagree: {family}/{role}/{i}")
        for pair in sorted(original[0]["contrasts"]):
            lines.append({"family": family, "pair": pair, "rows": [r["contrasts"][pair] for r in original]})
    raw = "".join(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n" for row in lines).encode()
    if output.exists():
        require(output.read_bytes() == raw, f"Existing statistics differ: {output}")
    else:
        with output.open("xb") as stream:
            stream.write(raw)


def read_stats(path):
    require(digest(path) == STATS_SHA, "The row-statistics artifact differs from the archived extraction")
    header, *entries = [json.loads(line) for line in path.read_bytes().splitlines()]
    require((header["initial_commit"], header["census_commit"], header["sources_sha256"]) ==
            (INITIAL, CENSUS, DENSE), "Unexpected source")
    candidates, contrasts = defaultdict(dict), defaultdict(dict)
    for item in entries:
        direct = "pair" in item
        name = item["pair"] if direct else item["candidate"]
        dest = (contrasts if direct else candidates)[item["family"]]
        rows = item["rows"]
        require(name not in dest and len(rows) == 24, name)
        for values in rows:
            require(all(math.isfinite(x) for x in values) and len(values) == (2 if direct else 4), name)
            require(values[0] <= values[1] if direct else values[2] <= values[0] <= values[3], name)
        dest[name] = rows
    require(set(candidates) == set(contrasts) == set(FAMILIES), "Family set")
    return candidates, contrasts


def mean(values):
    return math.fsum(values) / len(values)


def outward_mean(rows):
    # Exact rational average of the archived binary64 endpoints, rounded outward.
    return tuple(math.nextafter(float(sum(Fraction.from_float(x[i]) for x in rows) / len(rows)), inf)
                 for i, inf in enumerate((-math.inf, math.inf)))


def losses(rows, ix):
    return {name: (mean([v[i][0] for i in ix]), mean([v[i][1] for i in ix]),
                   *outward_mean([v[i][2:] for i in ix])) for name, v in rows.items()}


def directed(gaps, a, b):
    if a == b:
        return 0., 0.
    if a < b:
        return gaps[a + "/" + b]
    low, high = gaps[b + "/" + a]
    return -high, -low


def independent_gaps(scores, names):
    return {a + "/" + b: (math.nextafter(scores[a][2] - scores[b][3], -math.inf),
                          math.nextafter(scores[a][3] - scores[b][2], math.inf))
            for a, b in itertools.combinations(sorted(names), 2)}


def check_pick_rules(tier, names, labels, picks):
    expected = {m: min(names, key=lambda n: (values[n], labels[n]))
                for m, values in tier["points"].items()}
    anchor = expected["midpoint"]
    for method in ("paired", "separate"):
        upper = {a: max(directed(tier[method], a, b)[1] for b in names) for a in names}
        eligible = [a for a in names if upper[a] <= GAMMA]
        expected[method] = anchor if anchor in eligible else min(
            eligible, key=lambda n: (upper[n], labels[n]), default=None)
        if method == "paired":
            expected["anchored_midpoint"] = anchor if anchor in eligible else None
    require(expected == picks, f"Locked choices do not follow packet scores: {names}")


def check_bounds(tier, gaps):
    for method in ("paired", "separate"):
        for pair, interval in tier[method].items():
            lo, hi = gaps[pair]
            require(interval[0] <= lo <= hi <= interval[1], f"Packet misses dense interval: {method}/{pair}")


def decision(pick, names, scores, gaps):
    if pick is None:
        return {"pick": None, "status": "abstained"}
    regret = scores[pick][0] - min(scores[n][0] for n in names)
    bounds = [directed(gaps, pick, n) for n in names]
    low, high = max(x[0] for x in bounds), max(x[1] for x in bounds)
    require(low <= regret <= high, f"Dense point outside regret bounds: {pick}")
    status = "indeterminate"
    if abs(regret - GAMMA) > 1e-8:
        if high <= GAMMA:
            status = "adequate"
        elif low > GAMMA:
            status = "error"
    return dict(pick=pick, status=status, regret=regret, lower=low, upper=high, nll=scores[pick][1])


def checked_decisions(picks, names, scores, gaps):
    outcomes = {m: decision(n, names, scores, gaps) for m, n in picks.items()}
    require(all(x["status"] != "indeterminate" for x in outcomes.values()), f"Unresolved tolerance: {names}")
    require(all(outcomes[m]["status"] in ("abstained", "adequate") for m in CERTS), f"Invalid certificate: {names}")
    return outcomes


def log_actions(ledger, study, family, scope, names, bit, actions):
    for method, result in actions.items():
        ledger.append(dict(study=study, family=family, scope=scope, menu="/".join(names),
                           bits=bit, method=method, **result))


def initial_replay(family, rows, contrasts, pred, alias, ledger):
    candidates = {role: rows[block] for role, block in alias.items()}
    names = sorted(candidates)
    require(set(contrasts) == {"/".join(pair) for pair in itertools.combinations(names, 2)}, "Dense contrasts")
    docs, full = defaultdict(Counter), {}
    require(set(pred["scopes"]) == {"all", *(f"doc{i:02d}" for i in range(1, 13))}, "Missing scopes")
    for scope, record in pred["scopes"].items():
        ix = [i for i in ROWS if scope in ("all", f"doc{i//2+1:02d}")]
        require(ix == record["rows"], scope)
        scores = losses(candidates, ix)
        gaps = {k: outward_mean([v[i] for i in ix]) for k, v in contrasts.items()}
        for bit, tier in record["tiers"].items():
            check_bounds(tier, gaps)
            for key, menu in tier["menus"].items():
                selected = menu["names"]
                check_pick_rules(tier, selected, {n:n for n in names}, menu["picks"])
                outcomes = checked_decisions(menu["picks"], selected, scores, gaps)
                log_actions(ledger, "initial", family, scope, selected, bit, outcomes)
                if key == "all":
                    if scope == "all":
                        full[bit] = {"actions": outcomes, "native_bytes": tier["native_bytes"],
                                     "topk_bytes": tier["topk_bytes"],
                                     "candidate_KL_NLL": {k:v[:2] for k,v in scores.items()}}
                    else:
                        for method, outcome in outcomes.items():
                            docs[(bit, method)][outcome["status"]] += 1
    first = {m: next((int(b) for b in ("4", "8") if full[b]["actions"][m]["pick"] is not None), None)
             for m in CERTS}
    direct, separate = first["paired"], first["separate"]
    chosen = full["8"]["actions"]
    return {"full": full, "first_width": first,
            "primary_cost_success": direct is not None and (separate is None or direct < separate),
            "anchor_matches": chosen["paired"]["pick"] == chosen["anchored_midpoint"]["pick"],
            "corrected_both": both_corrected(chosen),
            "document_counts": {bit: {m:dict(docs[bit,m]) for m in chosen} for bit in ("4", "8")}}


def both_corrected(outcomes):
    return outcomes["paired"]["status"] == "adequate" and all(
        outcomes[m]["status"] == "error" for m in ("midpoint", "matched_qeval"))


def census_replay(family, rows, pred, ledger):
    blocks, nbytes = FAMILIES[family]
    width = blocks // 3
    groups = [[f"block-{j:02d}" for j in range(i*width, (i+1)*width-3)] for i in range(3)]
    names = list(itertools.chain.from_iterable(groups))
    require(set(rows) == set(names) == set(pred["candidate_sha256"]), "Missing candidates")
    scores = losses(rows, ROWS)
    gaps = independent_gaps(scores, names)
    code = (HERE/"census/records"/(family+"-informed.bin")).read_bytes()
    require(len(code) == nbytes, f"Unexpected payload size: {family}")
    decoded = decode(groups, code)
    menus = set(itertools.product(*groups))
    require(set(decoded) == menus == {tuple(k.split("/")) for k in pred["menus"]}, "Different menu population")
    for tier in pred["tiers"].values():
        check_bounds(tier, gaps)
    counts, widths, costs, sums = defaultdict(Counter), defaultdict(Counter), Counter(), defaultdict(list)
    free_lottery, errors8 = [], []
    corrections = opportunities = 0
    for menu in sorted(menus):
        key = "/".join(menu)
        record = pred["menus"][key]
        require(record["status"] == "ok" and list(menu) == record["names"], f"Missing measured menu: {key}")
        best = min(menu, key=lambda n: scores[n][0])
        require(decoded[menu] == best and all(scores[best][3] < scores[n][2] for n in menu if n != best),
                f"Uncertified strict payload winner: {key}")
        labels = dict(zip(menu, STRATA))
        for bit in ("4", "8"):
            picks = record["picks"][bit]
            check_pick_rules(pred["tiers"][bit], menu, labels, picks)
            actions = checked_decisions(picks, menu, scores, gaps)
            if bit == "8":
                actions.update({role:decision(n, menu, scores, gaps) for n, role in labels.items()})
                for method, outcome in actions.items():
                    status = outcome["status"]
                    require(status != "indeterminate", f"Unresolved free action: {key}/{method}")
                    counts[method][status] += 1
                    if status != "abstained":
                        sums[method].append(outcome["regret"])
                    if method in STRATA:
                        free_lottery.append(outcome)
                    if status == "error" and method in ("midpoint", "matched_qeval"):
                        errors8.append(dict(menu=key, method=method, **outcome))
                corrections += both_corrected(actions)
                opportunities += all(actions[m]["status"] == "error" for m in ("midpoint", "matched_qeval"))
            log_actions(ledger, "census", family, "all", menu, bit, actions)
        for m in CERTS:
            first = next((b for b in ("4", "8") if record["picks"][b][m] is not None), None)
            require(first == (str(record["first_bits"][m]) if record["first_bits"][m] is not None else None), key)
            widths[m][first or "abstained"] += 1
            costs[m] += pred["tiers"][first or "8"]["native_bytes"]
    return {"menus": len(menus), "fixed_8bit": counts, "first_width": widths, "total_separate_purchases": costs,
            "mean_regret_issued": {m: mean(sums[m]) if sums[m] else None for m in counts},
            "free_oracle_adequate": max(counts[m]["adequate"] for m in STRATA),
            "uniform_lottery": {"material": sum(a["status"] == "error" for a in free_lottery),
                                "actions": len(free_lottery), "mean_regret": mean([a["regret"] for a in free_lottery])},
            "simultaneous_point_errors": opportunities, "corrected_both": corrections, "point_errors_8bit": errors8,
            "payload": {"bytes": len(code), "hex": code.hex(), "strict_winners": len(decoded)}}


def verify_arrays(work, family, pred, lock, rows):
    # Independent point calculation using normalized weights and log-partition differences.
    import numpy as np
    folder = work/"census"/family
    rowpath = folder/"rows.json"
    require(digest(rowpath) == pred["rows_sha256"], "Row binding")
    meta = json.loads(rowpath.read_bytes())["rows"]
    def load(path, expected):
        require(digest(path) == expected, f"Array SHA-256: {path}")
        z = np.load(path, mmap_mode="r", allow_pickle=False)
        require(z.dtype.str == "<f4" and z.shape == (24, {"smol135":49152, "qwen05":151936}[family]),
                f"Array schema: {path}")
        return z
    t = load(work/family/"teacher.npy", lock["families"][family]["teacher_sha256"])
    largest = 0.
    for name, sha in pred["candidate_sha256"].items():
        arr = load(folder/(name+".npy"), sha)
        for i in ROWS:
            u = t[i].astype(float) - float(t[i].max())
            v = arr[i].astype(float) - float(arr[i].max())
            w = np.exp(u)
            zt = float(np.sum(w))
            lz = math.log(float(np.sum(np.exp(v))))
            kl = float(np.sum(w * (u-v)))/zt + lz - math.log(zt)
            nll = lz - float(v[meta[i]["target_id"]])
            target_kl, target_nll, lo, hi = rows[name][i]
            largest = max(largest, abs(kl-target_kl), abs(nll-target_nll))
            require(lo <= kl <= hi and largest <= 1e-12, f"Raw KL/NLL mismatch: {name}/{i}")
    return {"unique_arrays_hashed":len(rows)+1, "candidate_rows_recomputed":24*len(rows),
            "max_abs_KL_NLL_discrepancy":largest}


def verify_reveals(work, report, ledger):
    initial, census = (json.loads((work / name).read_bytes()) for name in DENSE)
    for family, result in report["families"].items():
        recorded = initial["families"][family]
        replay = result["initial"]
        require(replay["primary_cost_success"] == recorded["primary_cost_success"] and
                replay["corrected_both"] == recorded["repeated_error_condition"] and
                replay["anchor_matches"] == recorded["anchor_matches_at_8"], "Initial study predicates")
        for bit, stage in replay["full"].items():
            for method, action in stage["actions"].items():
                if "fixed_choices_gap_boot95" in action:
                    truth = recorded["scopes"]["all"]["tiers"][bit]["menus"]["all"][method]
                    require(action["fixed_choices_gap_boot95"] == truth["fixed_choices_gap_boot95"], "Bootstrap")
        for row in ledger:
            if row["study"] != "initial" or row["family"] != family:
                continue
            key = "all" if len(row["menu"].split("/")) == 3 else row["menu"]
            original = recorded["scopes"][row["scope"]]["tiers"][row["bits"]]["menus"][key][row["method"]]
            if original is None:
                require(row["status"] == "abstained", row)
            else:
                require(all(original[k] == row[k] for k in ("status", "pick", "regret", "nll")), row)
        c = result["census"]
        original = census["families"][family]["summary"]
        for method, counts in c["fixed_8bit"].items():
            require(sum(counts.values()) == c["menus"] == original["denominator"] and
                    counts["adequate"] == original["fixed_8bit"][method].get("adeq", 0) and
                    counts["abstained"] == original["fixed_8bit"][method].get("abstained", 0) and
                    counts["error"] == original["fixed_8bit"][method].get("error", 0) and
                    c["mean_regret_issued"][method] == original["mean_regret_issued"][method], method)
        lottery = c["uniform_lottery"]
        require(c["first_width"] == original["first_width"] and c["corrected_both"] == original["corrected_both"]
                and c["total_separate_purchases"] == original["total_bytes_if_each_menu_separately_bought"]
                and c["free_oracle_adequate"] == original["best_zero_byte_success"]
                and lottery["material"] == original["uniform_lottery_bad_actions"]
                and lottery["actions"] == original["uniform_lottery_total_actions"]
                and lottery["mean_regret"] == original["uniform_lottery_mean_regret"], "Census summary")


def bootstrap(rows, alias, full):
    import numpy as np
    draws = np.random.default_rng(492711).integers(0, 12, size=(10000, 12))
    for stage in full.values():
        scores = stage["candidate_KL_NLL"]
        best = min(scores, key=lambda n: scores[n][0])
        for item in stage["actions"].values():
            pick = item["pick"]
            if pick is not None:
                diffs = np.array([rows[alias[pick]][i][0] - rows[alias[best]][i][0] for i in ROWS])
                means = diffs.reshape(12, 2).mean(axis=1)[draws].mean(axis=1)
                item["fixed_choices_gap_boot95"] = np.quantile(means, [.025, .975]).tolist()


def compare_widths(family, rows, ledger):
    """Post-reveal menu-matched analysis of the shared census. Free actions have one width-independent pick."""
    by_menu = defaultdict(dict)
    for action in ledger:
        if action["study"] == "census" and action["family"] == family:
            by_menu[action["menu"]][action["bits"], action["method"]] = action
    kl = {name: mean([x[0] for x in records]) for name, records in rows.items()}
    result = {}
    for method in ("midpoint", "matched_qeval", *STRATA):
        counts, pairs = Counter(), Counter()
        for menu, actions in by_menu.items():
            best = min(menu.split("/"), key=kl.get)
            later = actions["8", method]
            earlier = later if method in STRATA else actions["4", method]
            counts["strict_winner_4"] += earlier["pick"] == best
            counts["strict_winner_8"] += later["pick"] == best
            counts["material_4"] += earlier["status"] == "error"
            counts["material_8"] += later["status"] == "error"
            counts["new_material_8"] += earlier["status"] == "adequate" and later["status"] == "error"
            if earlier["status"] == "error":
                pairs[earlier["pick"] + "/" + best] += 1
                counts["material_4_to_strict_winner_8"] += later["pick"] == best
                counts["direct_8_released_on_material_4"] += actions["8", "paired"]["status"] == "adequate"
                counts["anchor_8_released_on_material_4"] += actions["8", "anchored_midpoint"]["status"] == "adequate"
        result[method] = {**counts, "different_material_pairs_4":len(pairs)}
        if method not in STRATA:
            result[method]["material_pairs_4"] = dict(sorted(pairs.items()))
            for key in ("material_4_to_strict_winner_8", "direct_8_released_on_material_4", "anchor_8_released_on_material_4"):
                result[method].setdefault(key, 0)
    both = [a for a in by_menu.values() if all(a["4", m]["status"] == "error" for m in ("midpoint", "matched_qeval"))]
    return {"menus": len(by_menu), "policies":result, "both_point_methods_material_4":len(both),
            "direct_8_released_on_both_material_4":sum(a["8", "paired"]["status"] == "adequate" for a in both),
            "cross_stratum_gap_errors": compare_pair_gaps(family, rows)}


def compare_pair_gaps(family, rows):
    forecast = locked(f"census/records/{family}-forecast.json", CENSUS)
    scores = losses(rows, ROWS)
    groups = [[n for n, slot in forecast["candidates"].items() if slot["stratum"] == s] for s in STRATA]
    # Each cross-stratum pair appears once, including pairs whose members always lose to a third file.
    pairs = [(a, b) for g, h in itertools.combinations(groups, 2) for a, b in itertools.product(g, h)]
    truth = {}
    for a, b in pairs:
        delta = scores[a][0] - scores[b][0]
        require(scores[a][3] < scores[b][2] if delta < 0 else scores[a][2] > scores[b][3],
                f"Dense sign is unresolved: {a}/{b}")
        truth[a, b] = delta
    result = {}
    for bit, method in (("4", "midpoint"), ("8", "midpoint"), ("4", "matched_qeval")):
        estimates = forecast["tiers"][bit]["points"][method]
        absolute_errors, reversals = [], {}
        ties = 0
        for (a, b), delta in truth.items():
            estimate = estimates[a] - estimates[b]
            ties += estimate == 0
            absolute_errors.append(abs(estimate-delta))
            if estimate * delta < 0:
                reversals[a + "/" + b] = abs(delta)
        result[method + "_" + bit] = {
            "pairs":len(pairs), "opposite_sign":len(reversals), "estimated_ties":ties,
            "median_abs_error":statistics.median(absolute_errors), "max_abs_error":max(absolute_errors),
            "min_abs_true_gap_among_reversals":min(reversals.values(), default=None),
            "max_abs_true_gap_among_reversals":max(reversals.values(), default=None),
            "abs_true_gap_each_reversal":dict(sorted(reversals.items())),
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract", type=Path, metavar="ORIGINAL_WORK", help="Extract or validate the archived statistics")
    p.add_argument("--stats", type=Path, default=STATS)
    p.add_argument("--verify-arrays", type=Path, metavar="ORIGINAL_WORK", help="Hash and rescore all original NPYs (NumPy)")
    p.add_argument("--ledger", type=Path, help="Write every action, including all errors, to a new CSV")
    p.add_argument("--bootstrap", action="store_true", help="Repeat the fixed-choice passage bootstrap (NumPy)")
    p.add_argument("--verify-git", action="store_true", help="Also verify the six input hashes against original Git objects")
    p.add_argument("--width-comparison", action="store_true", help="Print the post-reveal matched 4-to-8-bit census comparison")
    args = p.parse_args()
    if args.verify_git:
        verify_git()
    if args.extract:
        extract(args.extract, args.stats)
    candidates, contrasts = read_stats(args.stats)
    ledger, report = [], {"initial_prediction_commit":INITIAL, "census_prediction_commit":CENSUS,
                          "statistics_sha256":digest(args.stats), "families":{}}
    lock = locked("records/packet-lock.json", INITIAL)
    for family in FAMILIES:
        initial = locked(f"records/{family}-forecast.json", INITIAL)
        census = locked(f"census/records/{family}-forecast.json", CENSUS)
        alias = aliases(family)
        require(all(initial["candidate_sha256"][a] == census["candidate_sha256"][b] for a, b in alias.items()),
                "Initial candidate array SHA differs on overlap")
        require(initial["gamma"] == census["gamma"] == GAMMA and
                initial["packets_sha256"] == census["packets_sha256"] == lock["families"][family]["packet_manifest_sha256"]
                and initial["rows_sha256"] == census["rows_sha256"] == lock["families"][family]["rows_sha256"],
                "Inputs differ between locked studies")
        result = {"initial":initial_replay(family, candidates[family], contrasts[family], initial, alias, ledger),
                  "census":census_replay(family, candidates[family], census, ledger)}
        if args.verify_arrays:
            result["raw_recheck"] = verify_arrays(args.verify_arrays, family, census, lock, candidates[family])
        if args.bootstrap:
            bootstrap(candidates[family], alias, result["initial"]["full"])
        report["families"][family] = result
    report["initial_conjunctive_cost_prediction"] = all(f["initial"]["primary_cost_success"] for f in report["families"].values())
    report["repeated_two_family_correction"] = all(f["initial"]["corrected_both"] for f in report["families"].values())
    if args.extract:
        verify_reveals(args.extract, report, ledger)
    if args.ledger:
        with args.ledger.open("x", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["study","family","scope","menu","bits","method","pick","status","regret","lower","upper","nll"])
            writer.writeheader()
            writer.writerows(ledger)
    if args.width_comparison:
        report["families"] = {f: compare_widths(f, candidates[f], ledger) for f in FAMILIES}
        report["analysis"] = "Exploratory width comparison on the locked, overlapping census menus"
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
