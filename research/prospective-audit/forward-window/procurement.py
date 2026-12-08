"""Run the registered selections after roster publication; open dense results after prediction publication."""
import argparse
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import subprocess

import watch
from publication import published_json, require_ancestor, write_new
from settle import WIDTHS, gates, score_menu

FAMILIES = ("qwen", "gpt2")
INCUMBENTS = {"qwen": "vultr", "gpt2": "al"}
ACTIVATION = "f5b3b0a98ae1f0393aa42950b1799335744c08f4"
ROOT = watch.HERE.parents[2]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_revision():
    script = str(Path(__file__).resolve().relative_to(ROOT).as_posix())
    subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", script],
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--",
                    "research/prospective-audit", "experiments"], check=True)
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def incidence(slots, incumbent):
    if len(slots) != 6 or len(set([*slots, incumbent])) != 7:
        raise ValueError("Six distinct arrivals and a distinct incumbent are required")
    out = {}
    for i in range(2):
        triple = slots[3*i:3*i+3]
        out[f"primary-{i+1}"] = triple
        for a, b in combinations(range(3), 2):
            out[f"pair-{i+1}-{a+1}-{b+1}"] = [triple[a], triple[b]]
    for i, name in enumerate(slots, 1):
        out[f"incumbent-{i}"] = [name, incumbent]
    return out


def get_roster(commit, filename, proxy):
    from enrollment import verified_public
    return verified_public(commit, filename, proxy)


def prepare_family(family, roster, receipt, capture_root, historical, matched):
    from enrollment import open_capture
    candidates = {}
    for event in roster["slots"][family]:
        row = roster["events"][event]
        receipt_path, capture = open_capture(capture_root, roster, receipt["commit"], receipt["sha256"], event)
        receipt_path = Path(receipt_path)
        if receipt_path.is_dir():
            receipt_path = receipt_path / "capture.json"
        candidate = {"status": capture["status"], "capture_path": str(receipt_path.resolve()),
                     "capture_sha256": digest(receipt_path), "file_sha256": row["sha256"],
                     "published_utc": row["first_utc"], "file_bytes": row["bytes"],
                     "producer": row["producer"], "capture_costs": capture.get("costs")}
        if capture["status"] == "failed":
            candidate["error"] = capture.get("error", "See bound failure receipt")
        candidates[event] = candidate
    alias = INCUMBENTS[family]
    provenance = watch.read(watch.OLD / "sources.json")["candidates"][family][alias]
    facts = watch.read(watch.OLD / "predictions.json")["capture"][f"{family}-{alias}"]
    past = historical / "capture" / (family+"-"+alias) / "complete.json"
    if digest(past) != facts["capture_sha256"] or facts["public_sha256"] != provenance["sha256"]:
        raise ValueError("Historical incumbent does not match the published capture")
    incumbent = provenance["repo"] + "@" + provenance["first_commit"] + "/" + provenance["path"]
    candidates[incumbent] = {
        "status": "complete", "capture_path": str(past.resolve()), "capture_sha256": facts["capture_sha256"],
        "file_sha256": provenance["sha256"], "published_utc": provenance["utc"],
        "file_bytes": provenance["bytes"], "producer": provenance["repo"].split("/")[0],
        "capture_costs": {"native_capture_seconds": watch.read(past)["seconds"], "external_acquisition": None},
    }
    return {"family": family, "packet_dir": str((historical/"packets"/family/"all").resolve()),
            "matched_packets": {str(w): str((matched/family/f"matched-{w}.bin").resolve()) for w in (4,6,8,12,16)},
            "candidates": candidates, "menus": incidence(roster["slots"][family], incumbent)}


def candidate_bindings(spec):
    return {k: {f: row[f] for f in ("capture_sha256", "file_sha256", "status")}
            for k, row in spec["candidates"].items()}


def predict(args):
    import forecast as packet_reader
    from costs import family_bill
    roster, receipt = get_roster(args.roster_commit, args.roster_file, args.proxy)
    rev = source_revision()
    if rev != args.roster_commit:
        require_ancestor(args.roster_commit, rev)
    results, inputs, bills = {}, {}, {}
    for fam in FAMILIES:
        spec = prepare_family(fam, roster, receipt, args.capture_root, args.historical_work, args.matched_root)
        results[fam] = packet_reader.forecast(spec, Path.cwd())
        inputs[fam] = candidate_bindings(spec)
        bills[fam] = family_bill(fam, args.historical_work, args.matched_root, spec["candidates"])
    if source_revision() != rev:
        raise ValueError("Prediction code changed during the run")
    report = {"kind": "forward-window-locked-predictions", "activation": ACTIVATION,
              "source_commit": rev, "roster": receipt, "inputs": inputs, "families": results, "costs": bills,
              "finished_utc": watch.stamp(datetime.now(timezone.utc))}
    return write_new(args.out, report)


def check_locked_menu(plan, prediction, failed_names):
    """Validate the bills against the registered byte ceilings before reading any teacher rows."""
    failed = sorted(set(prediction["names"]) & failed_names)
    if (prediction["status"] != ("failed" if failed else "ok")
            or sorted(prediction["failures"]) != failed or set(prediction["tiers"]) != set(WIDTHS)):
        raise ValueError("Invalid capture status or missing budget tier")
    methods = {"certified", "fallback", "qeval128", "matched_qeval", "midpoint", "full_point"}
    first_release = None
    for width in WIDTHS:
        tier, stage = plan["tiers"][width], prediction["tiers"][width]
        cap = tier["cap_bytes"]
        actions, charges, status = (stage[k] for k in ("actions", "bytes", "action_status"))
        if (stage["cap_bytes"] != cap or any(set(x) != methods for x in (actions, charges, status))
                or any(type(n) is not int or n < 0 for n in charges.values())):
            raise ValueError("Invalid registered budget or method set")
        if failed:
            if any(actions[k] is not None or charges[k] or status[k] != "capture_failed" for k in methods):
                raise ValueError("A failed capture cannot support a choice")
            continue
        bought = first_release or width
        cert, default = actions["certified"], actions["qeval128"]
        direct = plan["full_code_bytes"]
        q = plan["qeval128_bytes"]
        fees = {"certified": plan["tiers"][bought]["cap_bytes"], "fallback": plan["tiers"][bought]["cap_bytes"],
                "matched_qeval": tier["actual_bytes"], "qeval128": q, "midpoint": cap-q,
                "full_point": direct if direct <= cap else 0}
        flags = {k: "released" for k in methods}
        if direct > cap:
            flags["full_point"] = "over_cap"
        if cert is None:
            flags.update(certified="abstained", fallback="qeval_after_abstention")
        choices = set(prediction["names"])
        replay = prediction["operational"]["stages"][bought]
        if (charges != fees or status != flags or stage["direct_required_bytes"] != direct
                or stage["matched_k"] != tier["k"] or stage["matched_unused_bytes"] != cap-tier["actual_bytes"]
                or str(stage["certificate_stage"]) != bought or replay["teacher_bytes"] != charges["certified"]
                or replay["decision"] != stage["decision"] or cert != stage["decision"]["pick"]
                or actions["fallback"] != (cert or default) or (cert is not None and cert not in choices)
                or any(actions[k] not in choices for k in ("qeval128", "matched_qeval", "midpoint"))
                or (actions["full_point"] not in choices if direct <= cap else actions["full_point"] is not None)):
            raise ValueError("Locked actions or physical costs do not match the registered budget and stop")
        if cert is not None and first_release is None:
            first_release = width


def check_intervals(traces, observations):
    """Compare each distinct signed prediction with its independent dense enclosure."""
    dense = {}
    for menu in observations.values():
        for row in menu.get("pair_intervals", []):
            a, b = row["left"], row["right"]
            lo, hi = row["interval"]
            pair = tuple(sorted((a, b)))
            value = [lo, hi] if a < b else [-hi, -lo]
            if (a == b or not all(map(math.isfinite, value)) or value[0] > value[1]
                    or dense.setdefault(pair, value) != value):
                raise ValueError("Inconsistent dense interval for a shared contrast")
    checked, details = set(), []
    for row in traces:
        a, b = row["names"]
        pair = tuple(sorted((a, b)))
        if pair not in dense or pair in checked or set(row["stages"]) != set(WIDTHS):
            raise ValueError("Invalid prediction contrast or tiers")
        checked.add(pair)
        low, high = dense[pair]
        for width in WIDTHS:
            l, u = row["stages"][width]["interval"]
            if b < a:
                l, u = -u, -l
            if not (math.isfinite(l) and math.isfinite(u) and l <= u):
                raise ValueError("Invalid signed forecast interval")
            if l <= low and high <= u:
                continue
            kind = "disjoint" if high < l or u < low else "partial_overlap"
            details.append(dict(pair=list(pair), bits=width, forecast=[l,u], dense=[low,high], status=kind))
    if checked != set(dense):
        raise ValueError("A locked numerical contrast is missing")
    return {"comparisons": len(checked)*len(WIDTHS), "exceptions": details}


def reveal(args):
    # Request the public forecast and its public roster before opening any dense file.
    locked, publication = published_json(args.prediction_commit, args.prediction_file, args.proxy)
    if locked.get("kind") != "forward-window-locked-predictions" or locked.get("activation") != ACTIVATION:
        raise ValueError("Wrong published predictions or activation")
    rev = source_revision()
    if rev != args.prediction_commit:
        require_ancestor(args.prediction_commit, rev)
    old = locked["roster"]
    require_ancestor(old["commit"], args.prediction_commit)
    if not old["path"].startswith(watch.STUDY+"/"):
        raise ValueError("The prediction references a roster in another study")
    roster, receipt = get_roster(old["commit"], old["path"][len(watch.STUDY)+1:], args.proxy)
    if any(receipt[k] != old[k] for k in ("commit", "path", "blob_sha", "sha256")):
        raise ValueError("Roster differs from the public forecast")
    if locked["source_commit"] != args.prediction_commit:
        require_ancestor(locked["source_commit"], args.prediction_commit)
    subprocess.run(["git", "-C", str(ROOT), "diff", "--exit-code", "--quiet",
                    locked["source_commit"], rev, "--", ":(glob)research/prospective-audit/**/*.py",
                    "experiments"], check=True)
    from enrollment import require_archived_polls, validate_reconciliation
    latest = roster
    if args.reconciliation:
        check = watch.read(args.reconciliation)
        latest = validate_reconciliation(check, roster, receipt["sha256"])
    require_archived_polls(latest["evidence"]["polls"])
    plans = {f: prepare_family(f, roster, receipt, args.capture_root, args.historical_work, Path("."))
             for f in FAMILIES}
    from truth import _registration
    registered = _registration("budgets.json")
    for f, s in plans.items():
        pred = locked["families"][f]
        if candidate_bindings(s) != locked["inputs"][f] or set(s["menus"]) != set(pred["menus"]):
            raise ValueError("Local capture bindings or locked menu IDs differ")
        for key, names in s["menus"].items():
            if names != pred["menus"][key]["names"]:
                raise ValueError("The roster and prediction differ on menu membership")
            check_locked_menu(registered["families"][f], pred["menus"][key],
                              {n for n, row in s["candidates"].items() if row["status"] == "failed"})
    from truth import family_truth
    dense, decisions, audits = {}, {}, {}
    for fam, spec in plans.items():
        inputs = spec["candidates"]
        predictions = locked["families"][fam]["menus"]
        dense[fam] = family_truth(fam, (args.historical_work/"escrow"/(fam+".npy")).resolve(),
                                  inputs, args.corpus_root, predictions)
        audits[fam] = check_intervals(locked["families"][fam]["pair_traces"], dense[fam]["menus"])
        decisions[fam] = {k: score_menu(p, dense[fam]["menus"].get(k, {}), dense[fam]["candidates"])
                          for k, p in predictions.items()}
    primary = [(f, f"primary-{i}") for f in FAMILIES for i in (1, 2)]
    stats = gates(decisions, primary, {f: x["candidates"] for f, x in dense.items()})
    stats["all_enclosures_verified"] = all(not a["exceptions"] for a in audits.values())
    if not stats["all_enclosures_verified"]:
        stats.update(repeated_correction_vs_all=False, repeated_correction_vs_qeval128=False)
    if source_revision() != rev:
        raise ValueError("Audit code changed during the run")
    return write_new(args.out, {"kind": "forward-window-dense-audit", "prediction_publication": publication,
                "source_commit": rev, "enclosure_audit": audits, "reconciliation_sha256": digest(args.reconciliation)
                if args.reconciliation else None, "truth": dense, "menus": decisions, "primary": stats,
                "finished_utc": watch.stamp(datetime.now(timezone.utc))})


def main():
    if not __debug__:
        raise RuntimeError("The historical numerical readers require normal Python assertion checks")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--roster-commit", required=True)
    p.add_argument("--roster-file", default="records/roster.json")
    p.add_argument("--matched-root", type=Path, required=True)
    q = sub.add_parser("reveal")
    q.add_argument("--prediction-commit", required=True)
    q.add_argument("--prediction-file", default="records/predictions.json")
    q.add_argument("--reconciliation", type=Path)
    q.add_argument("--corpus-root", type=Path, default=Path.cwd(),
                   help="Parent of corpus/all-cases.json with registered Qwen token IDs")
    for cmd in (p, q):
        cmd.add_argument("--historical-work", type=Path, required=True)
        cmd.add_argument("--capture-root", type=Path, required=True)
        cmd.add_argument("--proxy")
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print((predict if args.action == "predict" else reveal)(args))


if __name__ == "__main__":
    main()
