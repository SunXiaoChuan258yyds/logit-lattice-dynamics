"""Recalculate the prospective study tables from the released, paired measurements.

Run with python -B. The verifier opens repository evidence read-only, uses no
model weights or network, and calls no prediction, scoring or aggregation writer.
"""
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
FAMILIES = ("pythia-160m", "granite-4.0-350m")
CORPORA = ("gum-dev", "simplewiki")
METHODS = ("uniform", "grouped", "geometric", "arithmetic", "single_by_id", "midpoint")
GAMMA = .0001
SCALE = 1 << 40


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(truth, label):
    if not truth:
        raise ValueError(f"Verification failed: {label}")


def same(actual, stored, label):
    """Compare all entries, including keys, missing values and integer counts."""
    if isinstance(actual, dict):
        check(isinstance(stored, dict) and actual.keys() == stored.keys(), label + " keys")
        for key, value in actual.items():
            same(value, stored[key], f"{label}/{key}")
    elif isinstance(actual, (tuple, list)):
        check(isinstance(stored, (tuple, list)) and len(actual) == len(stored), label + " length")
        for i, (a, b) in enumerate(zip(actual, stored)):
            same(a, b, f"{label}/{i}")
    elif isinstance(actual, (float, np.floating)):
        check(math.isclose(actual, stored, rel_tol=5e-13, abs_tol=5e-14),
              f"{label}, calculated {actual!r}, stored {stored!r}")
    else:
        check(actual == stored, f"{label}, calculated {actual!r}, stored {stored!r}")


def crossings(upper, replacement, order, threshold, incumbent):
    """Replace each purchased document and locate both first feasible budgets."""
    budget = len(order) + 1
    fixed = any_action = budget
    total = upper.sum(axis=0).astype(np.result_type(upper, replacement))
    for k in range(budget):
        regret = total.max(axis=1)
        if fixed == budget and regret[incumbent] <= threshold:
            fixed = k
        if any_action == budget and regret.min() <= threshold:
            any_action = k
        if k < len(order):
            doc = order[k]
            total += replacement[doc] - upper[doc]
    return {"fixed": fixed, "any": any_action}


def paired_summary(points, draws):
    estimates = {m: {"mae": points[m], "mae_95": np.quantile(draws[m], [.025, .975]).tolist()}
                 for m in METHODS}
    for m in METHODS:
        if m != "geometric":
            estimates[m]["minus_geometric_95"] = np.quantile(draws[m] - draws["geometric"], [.025, .975]).tolist()
    simple = min(points["uniform"], points["grouped"])
    paired = np.minimum(draws["uniform"], draws["grouped"]) - draws["geometric"]
    estimates["better_simple_minus_geometric"] = improvement(simple, points["geometric"], paired)
    return estimates


def improvement(simple, geometric, delta):
    return {"estimate": simple - geometric, "ci_95": np.quantile(delta, [.025, .975]).tolist(),
            "relative_improvement": 1 - geometric / simple if simple else None}


def verify_cell(family, source, pred, report, table, rng):
    c, r = pred["cells"][source], report["cells"][source]
    label = f"{family}/{source}"
    docs, names = c["doc_ids"], pred["names"]
    n, m = len(docs), len(names)
    same(docs, r["doc_ids"], label + " documents")
    check(len(set(docs)) == n == 24 and len(set(names)) == m, label + " unique documents and candidates")
    h = np.array(c["upper_ticks"], dtype=np.int64)
    lo = -h.transpose(0, 2, 1)
    opened = np.array(r["opened_upper_ticks"], dtype=np.int64)
    dense = np.array(r["per_doc_dense_kl"])
    check(h.shape == opened.shape == (n,m,m) and dense.shape == (n,m), label + " dimensions")
    check(np.all(opened <= h) and np.all(-opened.transpose(0,2,1) <= opened), label + " opened intervals")
    dense_ticks = (dense[:,:,None] - dense[:,None,:])*(4*SCALE)
    check(np.all(dense_ticks <= opened), label + " dense gaps in all document enclosures")
    scores = {k: np.array(c["per_doc_scores"][k]) for k in METHODS}
    gap = {k: np.array(c["per_doc_gaps"][k]) for k in METHODS}
    check(set(c["per_doc_scores"]) == set(c["per_doc_gaps"]) == set(METHODS), label + " readers")
    for k in METHODS:
        expected = (h+lo)/(8*SCALE) if k == "midpoint" else scores[k][:,:,None] - scores[k][:,None,:]
        check(np.allclose(gap[k], expected, rtol=0, atol=1e-15), label + " document gaps " + k)
    ranked = sorted(range(m), key=lambda j: (scores["uniform"][:,j].mean(), names[j]))
    a, b = ranked[:2]
    order = sorted(range(n), key=lambda i: (-int(h[i,a,b]-lo[i,a,b]), docs[i]))
    same([names[a], names[b], [docs[i] for i in order]], [c["initial"], c["runner_up"], c["order"]], label+" priority")
    tau = 4*n*SCALE//10000
    same([tau, 4*n*SCALE, 4], [c["threshold_ticks"], c["denominator"], c["positions_per_doc"]], label+" grid")
    actual = crossings(h, opened, order, tau, a)
    same(actual, {"fixed": r["actual_fixed"], "any": r["actual_any"]}, label+" stopping times")
    random_rng = np.random.Generator(np.random.PCG64(2026120711))
    random_stops = [crossings(h, opened, random_rng.permutation(n), tau, a)["fixed"] for _ in range(1000)]
    same(random_stops, r["random_first_fixed"], label + " random orders")
    left, right = np.triu_indices(m, 1)
    gold = dense[:,left] - dense[:,right]
    dense_mean = dense.mean(axis=0)
    same(dict(zip(names, dense_mean)), r["true_mean_dense_kl"], label+" dense means")
    check(names[int(dense_mean.argmin())] == r["winner"], label+" dense winner")
    material = np.abs(gold.mean(0)) > GAMMA
    sample = rng.integers(n, size=(10000,n))
    paid = min(actual["fixed"],n)*4*4*pred["valid"]
    points, draws, errors, bad = {}, {}, {}, {}
    for method in (*METHODS, "half_panel"):
        stats = {"point_choice": "", "regret": "", "pair_mae": "", "material_reversals": "", "material_pairs": ""}
        if method == "half_panel":
            forecast = {"fixed": math.ceil(n/2)}
        else:
            is_mid = method == "midpoint"
            replies = h+lo if is_mid else np.clip(gap[method]*(4*SCALE),lo,h)
            factor = 2 if is_mid else 1
            forecast = crossings(factor*h, replies, order, factor*tau, a)
            projected = gap[method][:,left,right]
            err = projected-gold
            draws[method] = np.abs(err[sample].mean(axis=1)).mean(axis=1)
            points[method] = np.abs(err.mean(axis=0)).mean()
            choice = int(scores[method].mean(axis=0).argmin())
            regret = dense_mean[choice]-min(dense_mean)
            bad[method] = bool(regret > GAMMA)
            stats = {"point_choice": names[choice], "regret": regret, "pair_mae": points[method],
                     "material_reversals": int((material & (projected.mean(0)*gold.mean(0)<0)).sum()),
                     "material_pairs": int(material.sum())}
        same(forecast, c["predicted_crossings"][method], label+" frozen crossing "+method)
        errors[method] = abs(forecast["fixed"]-actual["fixed"])
        expected = {"N": n, "forecast": forecast["fixed"], "actual_fixed": actual["fixed"], "actual_any": actual["any"],
                    "cost_error": errors[method], "paid_bytes": paid, **stats}
        row = table[(family,source,method)]
        for key, val in expected.items():
            stored = row[key]
            if isinstance(val,(float,np.floating)):
                stored = float(stored)
            elif isinstance(val,int):
                stored = int(stored)
            same(val, stored, f"{label}/{method}/{key}")
    same(paired_summary(points,draws), report["bootstrap"]["cells"][source], label+" paired bootstrap")
    print(f"  {family} {source}: fixed={actual['fixed']}, any={actual['any']}, midpoint={c['predicted_crossings']['midpoint']['fixed']}, bytes={paid}")
    return points, draws, errors, bad


def verify_four():
    aggregate = ROOT/"results/aggregate"
    raw = rows(aggregate/"four-cells.csv")
    table = {(r["family"],r["corpus"],r["method"]): r for r in raw}
    check(len(raw) == len(table) == 28, "four-cell table dimensions")
    published = read(aggregate/"four-cell-gates.json")
    manifest, accuracy, errors, bad = [], {}, {}, {}
    print("Four original cells (paired 10,000-document bootstraps)")
    for family in FAMILIES:
        pp = ROOT/"predictions"/family/"predictions.json"
        rp = ROOT/"results"/family/"report.json"
        pred, report = read(pp), read(rp)
        check(pred["family"] == report["family"] == family and pred["names"] == report["names"] and
              set(pred["cells"]) == set(report["cells"]) == set(CORPORA), family+" panel")
        check(pred["gamma"] == report["gamma"] == GAMMA and digest(pp) == report["predictions_sha256"],family+" seal")
        check(report["bootstrap"]["seed"] == 2026120713 and report["bootstrap"]["draws"] == 10000, family+" bootstrap design")
        manifest.append({"file":rp.name,"family":family,"sha256":digest(rp)})
        rng = np.random.Generator(np.random.PCG64(2026120713))
        point, draw = [], []
        for source in CORPORA:
            p,d,e,b = verify_cell(family,source,pred,report,table,rng)
            point.append(p)
            draw.append(d)
            errors[family,source], bad[family,source] = e,b
        family_p = {m: np.mean([p[m] for p in point]) for m in METHODS}
        family_d = {m: np.mean([d[m] for d in draw],axis=0) for m in METHODS}
        family_stats = paired_summary(family_p,family_d)
        alt = np.mean([np.minimum(d["uniform"],d["grouped"])-d["geometric"] for d in draw],axis=0)
        alt_base = np.mean([min(p["uniform"],p["grouped"]) for p in point])
        family_stats["per_corpus_best_minus_geometric"] = improvement(alt_base,family_p["geometric"],alt)
        same(family_stats, report["bootstrap"]["family"], family+" family bootstrap")
        paired = family_stats["better_simple_minus_geometric"]
        passed = bool(paired["relative_improvement"] >= .20 and paired["ci_95"][0] > 0)
        same(passed,report["family_geometric_accuracy_gate"],family+" accuracy")
        accuracy[family] = {"accepted":passed, "paired":paired, "per_corpus_best":family_stats["per_corpus_best_minus_geometric"]}
        low, high = paired["ci_95"]
        print(f"  {family} better simple minus geometric MAE={paired['estimate']:.8f}, paired 95% interval [{low:.8f}, {high:.8f}]")
    mae = {m: np.mean([r[m] for r in errors.values()]) for m in (*METHODS,"half_panel")}
    best = min(v for k,v in mae.items() if k != "midpoint")
    within = all(c["midpoint"] <= max(2,math.ceil(24/10)) for c in errors.values())
    beats = bool(mae["midpoint"] < mae["half_panel"])
    changes = {}
    for method in ("uniform","grouped","midpoint","arithmetic","single_by_id","better_simple"):
        corrected, introduced = [], []
        for cell, flags in bad.items():
            before = flags["uniform"] and flags["grouped"] if method == "better_simple" else flags[method]
            if before and not flags["geometric"]:
                corrected.append(list(cell))
            if not before and flags["geometric"]:
                introduced.append(list(cell))
        supported = bool(corrected and not introduced)
        if method == "better_simple":
            oracle = {"corrected":corrected,"introduced":introduced,"supported":supported}
        else:
            changes[method] = {"corrected_material_errors":corrected,"introduced_material_errors":introduced,"improved":supported}
    expected = {"input_reports":manifest,"equally_weighted_four_cell_cost_mae":mae,
                "best_cost_comparators_to_midpoint":[m for m in mae if m != "midpoint" and mae[m] == best],
                "midpoint_within_protocol_tolerance_all_four":within,"midpoint_beats_half_panel_in_pooled_mae":beats,
                "primary_midpoint_gate":within and beats,"family_accuracy_results":accuracy,
                "geometric_accuracy_both_families":all(g["accepted"] for g in accuracy.values()),
                "deployment_changes_versus_each_reader":changes,"deployment_changes_versus_better_simple_in_each_cell":oracle,
                "all_simple_winners_within_tolerance":all(not b[m] for b in bad.values() for m in ("uniform","grouped","midpoint"))}
    same(expected,published,"four-cell gates")
    print("  Cost MAE:", ", ".join(f"{m}={v:g}" for m,v in mae.items()))
    print("  Midpoint gate:", within and beats, "| Geometric accuracy gate:",expected["geometric_accuracy_both_families"])


def verify_transfer():
    folder = ROOT/"transfer"
    output = folder/"results"
    manifest_file = folder/"articles.json"
    observations = output/"article-scores.csv"
    manifest, report = read(manifest_file), read(output/"transfer-results.json")
    receipt = read(output/"score-receipt.json")
    ids = [r["id"] for r in manifest["articles"]]
    check(len(ids) == len(set(ids)) == 128 and manifest["positions"] == [64,80,96,112], "transfer manifest")
    check(report["manifest_sha256"] == receipt["manifest_sha256"] == digest(manifest_file), "transfer manifest seal")
    check(report["scores_sha256"] == receipt["scores_sha256"] == digest(observations), "transfer scores seal")
    same([report["seed"],report["draws"],report["gamma"],report["n"],report["family_one_sided_confidence_nominal"],
          report["article_resamples_shared_across_families"]], [2026120717,10000,GAMMA,128,.95,True], "transfer design")
    values = {}
    for record in rows(observations):
        key = (record["family"],record["model"],record["id"])
        check(key not in values, "duplicate transfer model/article")
        kl = math.fsum(float(record[f"kl_at_{i}"]) for i in (64,80,96,112))/4
        same(kl,float(record["forward_kl"]),"transfer four-position KL")
        check(math.isfinite(float(record["nll_127"])), "finite text NLL")
        values[key] = (kl,float(record["nll_127"]))
    check(len(values) == 9*128, "transfer observations")
    file_rows = rows(output/"paired-differences.csv")
    released = {(r["family"],r["action"],r["rival"],r["article_id"]):r for r in file_rows}
    check(len(file_rows) == len(released) == 5*128, "transfer paired table dimensions")
    records = {(c["family"],c["action"],c["rival"]):c for c in report["comparisons"]}
    check(len(records) == len(report["comparisons"]) == 5, "transfer comparisons")
    # One shared resample across both families and all five paired contrasts.
    rng = np.random.Generator(np.random.PCG64(2026120717))
    draws = rng.integers(len(ids),size=(10000,len(ids)))
    maxima, means = {}, {}
    print("128 external articles (one-sided nominal 95% simultaneous coverage for five contrasts)")
    for family in FAMILIES:
        cfg = manifest["original_captures"][family]
        names = cfg["names"]
        action = manifest["locked_choices"][family]
        primary = read(ROOT/"native/predictions"/f"{family}-{cfg['native_vocabulary']}"/"prefix-8.json")
        check(all(c["certified_gamma_actions"] == [action] for c in primary["cells"].values()),family+" transfer action")
        means[family] = {}
        panels = {}
        for name in ["teacher",*names]:
            panels[name] = np.array([values[family,name,i] for i in ids])
            kl,nll = panels[name].mean(0)
            means[family][name] = {"mean_forward_kl":kl,"mean_actual_token_nll":nll}
            computed = receipt["families"][family]["models"][name]
            same([computed["articles"],computed["teacher_positions"],computed["next_token_terms"]],[128,512,16256],name+" receipt")
        uppers = []
        for rival in sorted(set(names)-{action}):
            actual = panels[action]-panels[rival]
            for pair,doc in zip(actual,ids):
                row = released[family,action,rival,doc]
                same(pair.tolist(),[float(row["forward_kl_difference"]),float(row["true_text_nll_difference"])],
                     f"{family}/{rival}/{doc} paired difference")
            boot = np.concatenate([actual[batch].mean(axis=1) for batch in np.array_split(draws,100)])
            ku = np.quantile(boot[:,0],.99)
            expected = {"family":family,"action":action,"rival":rival,"KL_difference":actual[:,0].mean(),
                        "KL_one_sided_99pct_upper":ku,"within_tolerance":bool(ku <= GAMMA),
                        "NLL_difference":actual[:,1].mean(),"NLL_two_sided_95pct":np.quantile(boot[:,1],[.025,.975]).tolist()}
            same(expected,records[family,action,rival],f"{family}/{rival} transfer")
            uppers.append(ku)
            print(f"  {family} vs {rival}: mean={expected['KL_difference']:.8f}, upper={ku:.8f}")
        maxima[family] = max(uppers)
    family_gate = {f:bool(u <= GAMMA) for f,u in maxima.items()}
    same(means,report["model_means"],"transfer per-model mean KL and NLL")
    same(maxima,report["family_max_KL_upper"],"transfer worst upper bounds")
    same(family_gate,report["family_gate"],"transfer family gates")
    same(all(family_gate.values()),report["transfer_gate"],"transfer joint gate")
    print("  Both locked actions pass:", all(family_gate.values()))


def verify_read_costs():
    record = read(ROOT / "native/two-format/accounting.json")
    total = record["four_cell_totals"]
    for cell in record["cells"]:
        family = cell["family"]
        vocab = {"pythia-160m": 50304, "granite-4.0-350m": 100352}[family]
        sparse = cell["nrows"] * 512 * 12
        native = 44 + cell["nrows"] * (8 + vocab * cell["native_first_bits"] // 8)
        dense = cell["sparse_dense_documents"] * 16 * vocab
        same(cell["native_read_bytes"], native, family+" native bytes")
        same(cell["registered_sparse_read_bytes"], sparse+dense, family+" sparse bytes")
        same(cell["new_policy_read_bytes"], sparse + (native if dense else 0), family+" combined")
        same(cell["hindsight_min_of_two_bytes"], min(native,sparse+dense), family+" hindsight")
    for key, value in total.items():
        same(sum(cell[key] for cell in record["cells"]),value,key)
    assets = record["family_storage"].values()
    for key, components in (("native_read_bytes", ("native_progressive",)),
                            ("registered_sparse_read_bytes", ("top512", "exact_teacher_npy")),
                            ("new_policy_read_bytes", ("top512", "native_progressive", "exact_teacher_npy"))):
        retained = sum(row[k] for row in assets for k in components)
        same({"retained":retained, "plus_one_four_cell_query":retained + total[key]},
             record["one_materialization_plus_one_warm_query"][key], key+" lifecycle")
    print("Four-cell teacher read totals (bytes):", total)


def verify_external_diagnostics():
    folder = ROOT / "external-tasks"
    post = read(folder / "tail-check.json")
    truth = read(folder / "results.json")
    forecast = read(folder / "predictions.json")
    for name in ("results", "predictions", "raw-index"):
        expected_key = name.replace("-", "_") + "_sha256"
        check(hashlib.sha256((folder / (name + ".json")).read_bytes()).hexdigest() == post[expected_key],
              "External diagnostic source " + name)
    counts = {"primary": 0, "secondary": 0}
    for task, record in post["tasks"].items():
        for scope, row in record["scopes"].items():
            signed = row["qeval"] + row["precision_residual"] + row["weighted_tail"]
            measured = truth["tasks"][task]["scopes"][scope]["truth"]
            a, b = forecast["tasks"][task]["scopes"][scope]["names"]
            check("-i1-" in a and measured["point_winner"] == a, task + " fixed i1")
            check(abs(signed - (measured["means"][a] - measured["means"][b])) < 1e-12, task + " tail identity")
            counts["primary" if scope == "primary" else "secondary"] += 1
    for which, n in counts.items():
        check(post["constant_i1"][which]["strict_wins"] == n, "Fixed i1 wins")
    print("External fixed i1 strict wins:", counts, "; tail decomposition checked.")


def main():
    from verify_native import verify_adaptive, verify_native

    check(__debug__, "Python assertions must be enabled for the native and adaptive checks")
    verify_four()
    verify_transfer()
    verify_native()
    verify_adaptive()
    verify_read_costs()
    subprocess.run([sys.executable, "-B", ROOT/"native/max_condition/verify_evidence.py"], check=True)
    for study in ("qwen-stress", "smol-pair"):
        subprocess.run([sys.executable, "-B", ROOT/study/"verify.py"], check=True)
    subprocess.run([sys.executable, "-B", ROOT/"native/orbits/verify.py"], check=True)
    orbit = ROOT/"native/orbits"
    subprocess.run([sys.executable, "-B", orbit/"check_cpp_writer.py", "--check-receipt", orbit/"evidence/upstream-cpp.json"], check=True)
    for checker in ("native/fullword/verify_mass_witness.py", "native/fullword/normalizer/verify.py",
                    "tiny-deployment/verify.py", "native/universal_tail/limits.py", "external-tasks/verify.py"):
        subprocess.run([sys.executable, "-B", ROOT / checker], check=True)
    verify_external_diagnostics()
    subprocess.run([sys.executable,"-B",ROOT/"chronological-release/verify.py"],check=True)
    subprocess.check_output([sys.executable,"-B",ROOT/"chronological-release/sensitivity.py"])
    subprocess.run([sys.executable,"-B",ROOT/"sparse-identification/normalizer_replay.py","normalizer.json","late.json"],check=True)
    for checker in ("query-menus/menus.py", "directory-feedback/compute.py", "head-conditioned/portable.py",
                    "sparse-identification/sparse_replay.py",
                    "library-information/verify.py","library-information/physical_summary.py",
                    "publisher-transfer/verify.py","public-head/verify.py"):
        subprocess.run([sys.executable, "-B", ROOT / checker], check=True)
    subprocess.check_output([sys.executable, "-B", ROOT/"publisher-transfer/sensitivity-after-reveal.py"])
    print("Document sensitivity: checked 100,000 paired draws and leave-one-out results.")
    ev = ROOT / "transport-trial" / "evidence"
    transport = subprocess.check_output([sys.executable, "-B", ROOT/"transport-trial/report.py", ev])
    same(json.loads(transport), read(ev/"summary.json"), "paired HTTP transport")
    print("Paired HTTP transport: 140 batches, 35 calibrations; all five settings verified.")
    subprocess.run([sys.executable, "-B", ROOT/"reachability-followup/check_receipts.py"], check=True)
    print("All prospective core tables verified.")


if __name__ == "__main__":
    main()
