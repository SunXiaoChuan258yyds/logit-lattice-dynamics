"""Open the dense rows only after both complete packet decisions have been committed."""
import argparse
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "experiments"))
from market_score import certified_softmax, opened_bounds

FAMILIES = ("smol135", "qwen05")
NAMES = ("early", "late", "middle")
GUARANTEES = ("paired", "anchored_midpoint", "separate")
GAMMA = 1e-4


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
        return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def committed(commit, path):
    if not re.fullmatch("[a-f0-9]{40}", commit):
        raise ValueError("Full local commit required")
    rel = path.relative_to(REPO).as_posix()
    payload = subprocess.check_output(["git", "-C", str(REPO), "show", commit + ":" + rel])
    if payload != path.read_bytes():
        raise ValueError("Uncommitted changes to " + rel)
    return json.loads(payload)


def normal(row):
    z = np.asarray(row, dtype=np.float64)
    x = z - z.max()
    return x - math.log(float(np.exp(x).sum()))


def mean_interval(pairs):
    n = len(pairs)
    return [math.nextafter(math.fsum(p[i] for p in pairs)/n, direction)
            for i, direction in enumerate((-math.inf, math.inf))]


def truth(family, work, pred, packet_lock):
    folder = work / family
    row_file = folder / "rows.json"
    rows = read(row_file)["rows"]
    assert len(rows) == 24 and sha(row_file) == pred["rows_sha256"]
    receipts = {n: read(folder / (n + "-capture.json")) for n in ("teacher", *NAMES)}
    arrays = {}
    for name, rec in receipts.items():
        path = folder / (name + ".npy")
        expected = (packet_lock["families"][family]["teacher_sha256"] if name == "teacher"
                    else pred["candidate_sha256"][name])
        assert expected == sha(path) == rec["sha256"] and rec["rows_sha256"] == sha(row_file)
        arrays[name] = np.load(path, mmap_mode="r", allow_pickle=False)
        assert list(arrays[name].shape) == rec["shape"] and rec["shape"][0] == 24
    assert len({arrays[n].shape for n in arrays}) == 1
    details = []
    for idx, row in enumerate(rows):
        assert row["row"] == idx and row["doc"] == f"doc{idx//2+1:02d}"
        t = arrays["teacher"][idx]
        lp = normal(t)
        p = np.exp(lp)
        teacher_bounds = certified_softmax(t)
        norms = {}
        scores = {}
        for name in NAMES:
            z = arrays[name][idx]
            lq = normal(z)
            target = row["target_id"]
            norms[name] = certified_softmax(z)[2]
            scores[name] = {"kl": float(np.dot(p, lp-lq)), "nll": float(-lq[target]),
                            "hit": int(np.argmax(z) == target)}
        contrasts = {}
        for a, b in combinations(NAMES, 2):
            z1, z2 = arrays[a][idx], arrays[b][idx]
            interval = opened_bounds(teacher_bounds, z1.astype(float), z2.astype(float), norms[a], norms[b])
            delta = scores[a]["kl"] - scores[b]["kl"]
            if not interval[0] <= delta <= interval[1]:
                raise ValueError(f"Float64 KL gap outside dense enclosure: {family}/{idx}/{a}/{b}")
            contrasts[a + "/" + b] = list(interval)
        details.append(dict(row, scores=scores, contrasts=contrasts))
    return details


def summarize(pred, details, draws):
    out = {}
    flags = []
    for scope, value in pred["scopes"].items():
        idx = value["rows"]
        expected = list(range(24)) if scope == "all" else [i for i,r in enumerate(details) if r["doc"] == scope]
        assert idx == expected and len(idx) in (2,24)
        kl = {n: math.fsum(details[i]["scores"][n]["kl"] for i in idx)/len(idx) for n in NAMES}
        nll = {n: math.fsum(details[i]["scores"][n]["nll"] for i in idx)/len(idx) for n in NAMES}
        winner = min(kl,key=kl.get)
        gaps = {key: mean_interval([details[i]["contrasts"][key] for i in idx])
                for key in details[idx[0]]["contrasts"]}
        tiers = {}
        for bit, stage in value["tiers"].items():
            for rule in ("paired", "separate"):
                assert set(stage[rule]) == set(gaps)
                for key, (lo, hi) in stage[rule].items():
                    gl, gu = gaps[key]
                    delta = kl[key.split("/")[0]] - kl[key.split("/")[1]]
                    if not lo <= delta <= hi or hi < gl or lo > gu:
                        flags.append([scope,bit,rule,key,"disjoint or central estimate excluded"])
                    elif lo > gl or hi < gu:
                        flags.append([scope,bit,rule,key,"partial dense interval overlap; formal audit unresolved"])
            menu_results = {}
            for menu, m in stage["menus"].items():
                menu_winner = min(m["names"], key=kl.get)
                actions = {}
                for method, pick in m["picks"].items():
                    if pick is None:
                        actions[method] = None
                        continue
                    assert pick in m["names"]
                    gap = kl[pick]-kl[menu_winner]
                    intervals = [[0.0, 0.0]]
                    for other in m["names"]:
                        if other == pick:
                            continue
                        if pick < other:
                            bounds = gaps[pick + "/" + other]
                        else:
                            raw = gaps[other + "/" + pick]
                            bounds = [-raw[1], -raw[0]]
                        intervals.append(bounds)
                    regret_bounds = [max(x[j] for x in intervals) for j in (0,1)]
                    if abs(gap-GAMMA) <= 1e-8 or regret_bounds[0] <= GAMMA < regret_bounds[1]:
                        verdict = "indeterminate"
                    else:
                        verdict = "error" if gap > GAMMA else "adequate"
                    if method in GUARANTEES and verdict != "adequate":
                        flags.append([scope,bit,method,menu,verdict])
                    actions[method] = {"pick":pick,"regret":gap,"nll":nll[pick],"status":verdict,"dense_regret_enclosure":regret_bounds}
                    if scope == "all" and menu == "all":
                        # Hold the two full-menu choices fixed. Resample passages, keeping both positions.
                        paired = np.asarray([details[i]["scores"][pick]["kl"]
                                             -details[i]["scores"][menu_winner]["kl"] for i in idx]).reshape(12,2).mean(axis=1)
                        actions[method]["fixed_choices_gap_boot95"] = np.quantile(paired[draws].mean(axis=1), [.025,.975]).tolist()
                menu_results[menu] = actions
            tiers[bit] = {"menus":menu_results, "native_bytes":stage["native_bytes"], "topk_bytes":stage["topk_bytes"]}
        out[scope] = dict(tiers=tiers,kl=kl,nll=nll,winner=winner,dense_pair_enclosures=gaps)
    main = out["all"]["tiers"]
    first = {rule:next((bits for bits in ("4","8") if main[bits]["menus"]["all"][rule] is not None),None)
             for rule in GUARANTEES}
    paired, separate = first["paired"], first["separate"]
    at8 = main["8"]["menus"]["all"]
    strong = ("midpoint", "matched_qeval")
    return {"scopes":out,"numerical_flags":flags,"first_certified_width":first,
            "primary_cost_success":paired is not None and (separate is None or int(paired)<int(separate)),
            "anchor_matches_at_8":at8["paired"] == at8["anchored_midpoint"],
            "repeated_error_condition":at8["paired"] is not None and at8["paired"]["status"]=="adequate" and
                                       all(at8[k]["status"]=="error" for k in strong)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--prediction-commit", required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    forecasts = {f:committed(args.prediction_commit,HERE/"records"/(f+"-forecast.json")) for f in FAMILIES}
    lock = committed(args.prediction_commit, HERE/"records"/"packet-lock.json")
    draws = np.random.default_rng(492711).integers(0,12,size=(10000,12))
    results = {}
    for f in FAMILIES:
        pred = forecasts[f]
        assert pred["packets_sha256"] == lock["families"][f]["packet_manifest_sha256"]
        assert pred["family"] == f and pred["gamma"] == GAMMA and set(pred["names"]) == set(NAMES)
        assert set(pred["scopes"]) == {"all",*(f"doc{i:02d}" for i in range(1,13))}
        details = truth(f,args.work,pred,lock)
        results[f] = dict(summarize(pred, details, draws),rows=details)
    audit = {"prediction_commit":args.prediction_commit,"families":results,
             "primary_success":all(r["primary_cost_success"] and not r["numerical_flags"] for r in results.values()),
             "two_family_correction":all(r["repeated_error_condition"] for r in results.values())}
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(audit,stream,indent=2,ensure_ascii=False,allow_nan=False)
        stream.write("\n")
    print(json.dumps({f:{k:r[k] for k in ("first_certified_width","anchor_matches_at_8","primary_cost_success","numerical_flags","repeated_error_condition")} for f,r in results.items()}))


if __name__ == "__main__":
    main()

