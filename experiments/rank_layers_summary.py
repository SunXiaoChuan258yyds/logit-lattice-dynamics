"""Evaluate the locked equal-byte layer choice and its document-level uncertainty."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/layer-selection"
KS = (32768,8192,512)
GAMMA = .0001


def summarize(root):
    with (root/"measurements.csv").open(encoding="utf8",newline="") as f:
        rows = list(csv.DictReader(f))
    keys = {(r["doc"],int(r["position"]),int(r["layer"])):r for r in rows}
    docs = sorted({key[0] for key in keys})
    if len(docs)!=59 or len(keys)!=len(rows) or len(keys)!=59*4*30:
        raise ValueError("Expected 59 articles, four positions and all 30 layers")
    order = [keys[doc,pos,layer] for doc in docs for pos in (8,16,24,32) for layer in range(30)]
    def tensor(col):
        a=np.array([float(r[col]) for r in order]).reshape(59,4,30)
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite panel")
        return a
    rng=np.random.default_rng(20261206)
    ind=rng.integers(0,59,size=(10000,59))
    count=np.array([np.bincount(x,minlength=59) for x in ind])/59
    ix=np.array(list(itertools.combinations(range(30),2)))
    a,b=ix.T
    def stats(data,consumer=False):
        x=data.mean(axis=1)
        bd=count @ x
        avg=x.mean(axis=0)
        if consumer:
            # Pinned scorer averages a contiguous per-candidate FP32 vector.
            avg=np.array([np.mean(v.astype("f4")) for v in data.reshape(-1,30).T],dtype=float)
        diff=x[:,a]-x[:,b]
        obs=avg[a]-avg[b]
        se=diff.std(axis=0,ddof=1)/np.sqrt(len(docs))
        rep=bd[:,a]-bd[:,b]
        centered=rep-diff.mean(axis=0)
        mx=np.max(np.divide(abs(centered),se,out=np.zeros_like(centered),where=se>0),axis=1)
        cis=np.quantile(rep,[.025,.975],axis=0)
        return dict(avg=avg,obs=obs,se=se,mx=mx,cis=cis,selected=bd.argmin(axis=1))
    true=stats(tensor("true_kl"))
    datasets={str(k):stats(tensor(f"k{k}"),True) for k in KS}
    crit=float(np.quantile(np.maximum(true["mx"],datasets["32768"]["mx"]),.95))
    tchoice=int(true["avg"].argmin())
    tse=true["se"]*crit
    res={"true_best":tchoice,"true_means":true["avg"].tolist(),
        "true_ties":np.flatnonzero(true["avg"]==true["avg"][tchoice]).tolist(),
        "article_count":len(docs),"joint_multiplier":crit,"gamma":GAMMA}
    pair_data=[]
    for key,ck in datasets.items():
        is_primary=key=="32768"
        score=ck["avg"]
        cchoice=int(score.argmin())
        circ=ck["se"]*crit
        observed=ck["obs"]*true["obs"] < 0
        meaningful=observed & (abs(true["obs"])>=GAMMA)
        joint=((true["obs"]-tse>0)&(ck["obs"]+circ<0)) | ((true["obs"]+tse<0)&(ck["obs"]-circ>0))
        base=tensor("floor"+key)
        if np.max(np.ptp(base,axis=2))>0:
            raise ValueError("Self-score differs between layer runs")
        floor=float(base[:,:,0].ravel().astype("f4").mean())
        limited=np.maximum(score[a],score[b])<=2*floor
        reg=true["avg"][cchoice]-true["avg"][tchoice]
        res[key]=dict(floor=floor,cache_best=cchoice,true_rank_of_cache_best=1+int(np.sum(true["avg"]<true["avg"][cchoice])),
            cache_ties=np.flatnonzero(score==score[cchoice]).tolist(),
            cache_rank_of_true_best=1+int(np.sum(score<score[tchoice])),
            regret=float(reg),cached_means=score.tolist(),reversals=int(observed.sum()),
            meaningful_reversals=int(meaningful.sum()),simultaneous_reversals=int((joint&observed).sum()) if is_primary else None,
            simultaneous_meaningful=int((joint&meaningful).sum()) if is_primary else None,
            same_floor_pairs=int(limited.sum()),reversals_floor_limited=int((observed&limited).sum()),
            bootstrap_argmin_disagreements=float(np.mean(true["selected"]!=ck["selected"])))
        for j,(L,R) in enumerate(ix.tolist()):
            pair_data.append(dict(k=int(key),layer_a=L,layer_b=R,
                true_gap=float(true["obs"][j]),cached_gap=float(ck["obs"][j]),
                true_lo=float(true["cis"][0,j]),true_hi=float(true["cis"][1,j]),
                cached_lo=float(ck["cis"][0,j]),cached_hi=float(ck["cis"][1,j]),
                simultaneous_true_lo=float(true["obs"][j]-tse[j]) if is_primary else "",
                simultaneous_true_hi=float(true["obs"][j]+tse[j]) if is_primary else "",
                simultaneous_cached_lo=float(ck["obs"][j]-circ[j]) if is_primary else "",
                simultaneous_cached_hi=float(ck["obs"][j]+circ[j]) if is_primary else "",
                reversed=int(observed[j]),meaningful_reversal=int(meaningful[j]),
                both_floor_limited=int(limited[j])))
    res["registered_pair_forecast"]=res["32768"]["meaningful_reversals"]>0
    res["registered_selection_forecast"]=res["32768"]["regret"]>=GAMMA
    return res,pair_data


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=OUT)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    summary,pairs=summarize(args.results)
    if args.write:
        (args.results/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
        with (args.results/"pair-summary.csv").open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(pairs[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(pairs)
    print(json.dumps({k:{j:v for j,v in summary[k].items() if j!="cached_means"} for k in map(str,KS)},indent=2))
