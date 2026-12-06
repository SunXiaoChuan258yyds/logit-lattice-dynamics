"""Recompute all score-only coupling and native-cast comparisons from document rows."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from probe_experiment import ROOT, LABELS, WIDTHS, decode, read_csv
from probe_operator import LAYOUTS


def stats(samples):
    samples = np.asarray(samples)
    return [float(samples.mean()),*np.percentile(samples,[2.5,97.5]).tolist()]


def score():
    folder = ROOT/"forecasts/coupling"
    raw = ROOT/"results/coupling"
    probes = read_csv(folder/"probes.csv.gz")
    correct = 0
    for idx,label in enumerate(LABELS):
        rows = [(int(r["i"]),int(r["j"]),int(r["n"]),float(r["loss"]),float(r["se"]))
                for r in probes if r["engine"]==label]
        layout = decode(rows)
        correct += sum((layout[i]==layout[j])==(LAYOUTS[idx,i]==LAYOUTS[idx,j])
                       for i in range(8) for j in range(i))
    result = {"correct_pairs":int(correct),"models":{}}
    for model in ("14m","70m"):
        pred, obs = read_csv(folder/(model+".csv.gz")), read_csv(raw/(model+".csv.gz"))
        assert len(pred)==len(obs)==3840
        errors, cells, replicate_adv = defaultdict(list),defaultdict(list),defaultdict(list)
        keys = ("pred","size","annealed","zero")
        for a,b in zip(pred,obs):
            assert all(a[k]==b[k] for k in ("model","doc","position","engine","h","row_sha"))
            actual = np.array([float(b["rep"+str(j)]) for j in range(4)])
            raw_ce = np.mean([float(b["raw"+str(j)]) for j in range(4)])
            predictions = np.array([float(a[k]) for k in keys])
            h,label = float(a["h"]),a["engine"]
            cells[h,label].append([*predictions,actual.mean(),raw_ce])
            if h in (4.,8.) and label in "BCD":
                errors[a["doc"]].append(np.abs(predictions-actual.mean()))
                replicate_adv[a["doc"]].append(abs(predictions[1]-actual)-abs(predictions[0]-actual))
        docs = sorted(errors)
        assert len(docs)==48 and all(len(errors[d])==24 for d in docs)
        vals = np.array([np.mean(errors[d],axis=0) for d in docs])
        boots = np.random.default_rng(32651).integers(48,size=(4000,48))
        sampled = vals[boots].mean(1)
        point = vals.mean(0)
        improvement = float(1-point[0]/point[1])
        delta = float(point[1]-point[0])
        advantage_interval = np.percentile(sampled[:,1]-sampled[:,0],[2.5,97.5]).tolist()
        replicate_values = np.mean([np.mean(replicate_adv[d],axis=0) for d in docs],axis=0)
        native = read_csv(raw/(model+"-native.csv.gz"))
        native_ci = {}
        for offset in (0.,1024.):
            nvals = [np.mean([float(e["change"]) for e in native
                             if e["doc"]==d and float(e["offset"])==offset]) for d in docs]
            native_ci[str(offset)] = [float(np.mean(nvals)),*np.percentile(np.array(nvals)[boots].mean(1),[2.5,97.5]).tolist()]
        result["models"][model] = {
            "mae":dict(zip(keys,point.tolist())), "improvement":improvement,
            "advantage":delta,"advantage_ci":advantage_interval,
            "replicate_advantage_se":float(np.std(replicate_values,ddof=1)/2),
            "pass":bool(correct==140 and improvement>=.20 and delta>.005 and advantage_interval[0]>0),
            "native":native_ci, "cell_fields":[*keys,"measured","hard_target"],
            "cells":{f"{h:g}/{label}":np.mean(v,axis=0).tolist() for (h,label),v in cells.items()},
        }
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    path=p.parse_args().out
    contents=json.dumps(score(),indent=2,allow_nan=False)+"\n"
    if path:
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(contents,encoding="utf8")
    else:
        print(contents)
