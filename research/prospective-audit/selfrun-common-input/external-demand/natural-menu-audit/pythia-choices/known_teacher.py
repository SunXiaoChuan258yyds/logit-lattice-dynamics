"""Public 12B teacher; compare files before learning the MMLU workload."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
SIZES = ("70m", "160m", "410m", "1b", "1.4b", "2.8b", "6.9b")
EPS = 1e-12
MEANINGFUL = 0.0002
THRESHOLDS = (0.0001, 0.0078)


def audit(loss, labels):
    n = len(SIZES)
    delta = loss[:,:,None]-loss[:,None,:]
    strong = delta.max(axis=0)
    risks, rows = {}, {}
    for mask in range(1, 1 << n):
        menu = [a for a in range(n) if mask & (1 << a)]
        restricted = loss[:,menu]
        regrets = restricted - restricted.min(axis=1,keepdims=True)
        maximal = regrets.max(axis=0)
        value = float(maximal.min())
        assert abs(value - strong[np.ix_(menu,menu)].max(axis=1).min()) < EPS
        risks[mask] = value
        pairs = [(1<<a) | (1<<b) for a,b in combinations(menu,2)]
        pair = max((risks[p] for p in pairs), default=0.0)
        worst = []
        for j,a in enumerate(menu):
            state = int(np.argmax(regrets[:,j]))
            best = menu[int(np.argmin(restricted[state]))]
            worst.append({"choose":SIZES[a], "state":labels[state], "best":SIZES[best], "regret":float(maximal[j])})
        rows[mask] = {"size":len(menu), "candidates":[SIZES[a] for a in menu], "risk":value, "pair":pair, "width":value-pair,
                      "reader":SIZES[menu[int(np.argmin(maximal))]], "worst_pairs":[p for p in pairs if abs(risks[p]-pair) <= EPS],
                      "witnesses":worst}
    subset = [m for m in rows if rows[m]["size"] >= 3]
    pairmax = max(risks[m] for m,r in rows.items() if r["size"] == 2)
    fullmax = max(risks.values())
    summary = {}
    for k in range(3,8):
        relevant = [rows[m] for m in subset if rows[m]["size"] == k]
        count = Counter(tested=len(relevant))
        for r in relevant:
            w = r["width"]
            count["positive" if w > EPS else "negative" if w < -EPS else "equal"] += 1
            count["meaningful"] += int(w >= MEANINGFUL+EPS)
            for g in THRESHOLDS:
                fixed = r["pair"] < g-EPS and r["risk"] > g+EPS
                count[f"pass_pairs_fail_menu_{g}"] += int(fixed)
                count[f"pass_pairs_exceeds_by_0.0002_{g}"] += int(fixed and r["risk"] >= g+MEANINGFUL+EPS)
                count[f"boundary_{g}"] += int(abs(r["pair"]-g) <= EPS or abs(r["risk"]-g) <= EPS)
        summary[k] = dict(count)
    ordered = sorted(subset,key=lambda m:(-rows[m]["width"], m))
    return {"states":len(labels), "sizes":summary, "by_mask":rows,
            "full_menu":rows[127], "largest_width_mask":ordered[0], "largest_width":rows[ordered[0]],
            "positive_intervals":[m for m in ordered if rows[m]["width"]>EPS],
            "global_worst_pair":pairmax, "global_worst_menu":fullmax, "global_width":fullmax-pairmax}


def main():
    t0, cpu = time.perf_counter(), time.process_time()
    with np.load(ROOT/"losses.npz",allow_pickle=False) as arch:
        kl,names,indices = arch["loss"][:,-1,:-1],arch["subject"],arch["row"]
    sorted_subjects = sorted(set(names))
    groups = np.stack([kl[names==s].mean(axis=0) for s in sorted_subjects])
    subject_results = audit(groups, list(sorted_subjects))
    question_results = audit(kl, [[s,int(i)] for s,i in zip(names,indices)])
    costs = {"source_archive_bytes":202273041,"new_model_forwards":0,"raw_score_values":int(len(indices)*8*4),"question_candidate_kl":kl.size,
             "subject_candidate_kl":groups.size,"subject_binary64_bytes":groups.nbytes,"question_binary64_bytes":kl.nbytes,
             "derived_ledger_bytes":(ROOT/"losses.npz").stat().st_size,"compute_wall_s":time.perf_counter()-t0,"cpu_s":time.process_time()-cpu}
    output = {"fixed_teacher":"12b","sizes":SIZES, "cost":costs,"subject":subject_results, "question":question_results}
    (ROOT/"known-teacher-results.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
    for label,entry in (("subject",subject_results),("question",question_results)):
        print(label,"global",entry["global_worst_pair"],entry["global_worst_menu"],"full",entry["full_menu"]["pair"],entry["full_menu"]["risk"],"positive",len(entry["positive_intervals"]),"widest",entry["largest_width"]["candidates"],entry["largest_width"]["pair"],entry["largest_width"]["risk"])
    print(costs)


if __name__=="__main__":
    main()
