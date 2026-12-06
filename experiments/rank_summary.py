"""Recompute registered candidate comparisons, uncertainty and paired audit checks."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/candidate-ranking"
KS = (192,512,8192,32768)


def read(path):
    with path.open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def direction(x):
    return "A" if x < 0 else "B" if x > 0 else "tie"


def sign_disagreement(x,y):
    return (x*y)<0


def summarize(root):
    manifest = json.loads((root/"manifest.json").read_text(encoding="utf8"))
    panel = json.loads((root/"panel.json").read_text(encoding="utf8"))
    names = manifest["candidates"]
    ids = [(x["doc"],x["position"]) for x in panel]
    assert len(ids)==192 and len({doc for doc,_ in ids})==48
    assert [x[1] for x in ids]==[8,16,24,32]*48
    assert all(len({x[0] for x in ids[i:i+4]})==1 for i in range(0,len(ids),4))
    obs = {(r["doc"],int(r["position"]),r["candidate"],int(r["k"])):r for r in read(root/"measurements.csv")}
    pairs = {(r["doc"],int(r["position"]),r["A"],r["B"]):r for r in read(root/"pairs.csv")}
    assert len(obs)==len(ids)*len(names)*len(KS) and len(pairs)==len(ids)*21
    rep = np.random.default_rng(20261206).integers(0,48,(10000,48))
    def ci(x):
        return np.quantile(x.reshape(48,4).mean(axis=1)[rep].mean(axis=1),[.025,.975]).tolist()
    ranking = {}
    floors = {}
    for n in names:
        ranking[n] = {"true":float(np.mean([float(obs[d,t,n,512]["true_kl"]) for d,t in ids]))}
        for k in KS:
            for name in ("cached","cached_raw"):
                # The pinned consumer computes a binary32 mean after clipping.
                a = np.array([float(obs[d,t,n,k][name]) for d,t in ids],dtype=np.float32)
                ranking[n][f"{name}_{k}"] = float(a.mean())
            floors[k] = float(np.mean([float(obs[d,t,n,k]["floor"]) for d,t in ids],dtype=np.float32))
    comparison = {}
    for A,B in itertools.combinations(names,2):
        rr = [pairs[d,t,A,B] for d,t in ids]
        def vec(k):
            return np.array([float(r[k]) for r in rr])
        gap = vec("gap")
        true_mean = float(gap.mean())
        assert abs(true_mean-(ranking[A]["true"]-ranking[B]["true"]))<1e-10
        detail = dict(full_gap=true_mean,ci=ci(gap),meaningful=abs(true_mean)>=1e-4,scope="fixed" if A.startswith("fixed") and B.startswith("fixed") else "other")
        for k in KS:
            x = vec(f"k{k}")
            cached_mean = ranking[A][f"cached_{k}"]-ranking[B][f"cached_{k}"]
            interval = ci(x)
            opposite = bool(sign_disagreement(true_mean,cached_mean))
            strong = (max(detail["ci"])<0<min(interval) or max(interval)<0<min(detail["ci"]))
            detail[f"k{k}"]=dict(gap=cached_mean,ci=interval,reversed=opposite,
                interval_reversal=bool(strong and opposite),
                floor_limited=max(ranking[A][f"cached_{k}"],ranking[B][f"cached_{k}"])<=2*floors[k],
                row_reversals=int(sign_disagreement(gap,x).sum()),
                doc_reversals=int(sign_disagreement(gap.reshape(48,4).mean(axis=1),x.reshape(48,4).mean(axis=1)).sum()))
        for name in ("raw","bf","replay","canonical"):
            lo,hi = vec(name+"_lo"),vec(name+"_hi")
            truth = vec("canonical_gap") if name=="canonical" else gap
            if np.any(truth < lo) or np.any(truth > hi):
                raise ValueError(f"{A} {B} {name} failed to enclose a row")
            # Widen binary64 averaging error outwards (bounded 192-row sums).
            pad=1e-12*max(1.,abs(lo).max(),abs(hi).max())
            a,b=float(lo.mean()-pad),float(hi.mean()+pad)
            choice = "A" if b<0 else "B" if a>0 else "abstain"
            assert choice in ("abstain",direction(truth.mean()))
            detail[name] = dict(point=float(vec(name).mean()),truth=float(truth.mean()),
                                lo=a,hi=b,decision=choice,
                                decisive_rows=int(((lo>0)|(hi<0)).sum()),
                                mean_row_width=float((hi-lo).mean()))
        comparison[A+"__"+B]=detail
    regimes = {}
    for scope in ("fixed","other","all"):
        rows = [r for r in comparison.values() if scope=="all" or scope==r["scope"]]
        stats = {"pairs":len(rows),"meaningful":sum(r["meaningful"] for r in rows)}
        for k in KS:
            x = [r[f"k{k}"] for r in rows]
            stats[f"k{k}"] = dict(reversals=sum(v["reversed"] for v in x),
                  meaningful_reversals=sum(v["reversed"] and r["meaningful"] for v,r in zip(x,rows)),
                  interval_reversals=sum(v["interval_reversal"] for v in x),
                  floor_limited_pairs=sum(v["floor_limited"] for v in x),
                  floor_limited_reversals=sum(v["reversed"] and v["floor_limited"] for v in x),
                  doc_reversals=sum(v["doc_reversals"] for v in x),
                  row_reversals=sum(v["row_reversals"] for v in x))
        for name in ("raw","bf","replay","canonical"):
            stats[name]=sum(r[name]["decision"]!="abstain" for r in rows)
        regimes[scope]=stats
    for packet_name in ("moments.bin","hidden-replay.bin"):
        assert (root/packet_name).stat().st_size==192*(2*manifest["dimension"]+4)
    return dict(floor={str(k):v for k,v in floors.items()},candidate_means=ranking,
                comparisons=comparison,counts=regimes,
                forecast=dict(primary_mean_reversal=regimes["fixed"]["k512"]["meaningful_reversals"]>0,
                              raw_moment_8_of_10=regimes["fixed"]["raw"]>=8))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=OUT)
    ap.add_argument("--write",type=Path)
    args=ap.parse_args()
    r=summarize(args.results)
    if args.write:
        args.write.write_text(json.dumps(r,indent=2)+"\n",encoding="utf8")
    print(json.dumps({"floor":r["floor"],"counts":r["counts"],"forecast":r["forecast"]},indent=2))
