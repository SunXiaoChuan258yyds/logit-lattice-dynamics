"""Open registered teacher escrow only after the remote packet-output lock."""
from collections import Counter
from itertools import combinations
import argparse
import math
from pathlib import Path
import time

import numpy as np
from study import GAMMA,HERE,INPUTS,WORK,read,save,sha,scopes
from read_packets import best
from reader import load_candidates,mean_bounds
from reveal import labels
from market_score import certified_softmax,opened_bounds
from paired_reference import normalized


def truth(f,expected,arr):
    start=time.perf_counter()
    assert sha(f)==expected
    t=np.load(f,allow_pickle=False);names=sorted(arr)
    assert all(z.shape==t.shape and z.dtype.str==t.dtype.str=="<f4" for z in arr.values())
    vals={n:[] for n in names};bounds={p:[] for p in combinations(names,2)}
    for j,row in enumerate(t):
        lp=normalized(row);mass=np.exp(lp);ts=certified_softmax(row)
        part={n:certified_softmax(z[j])[2] for n,z in arr.items()}
        for n,z in arr.items():vals[n].append(float(np.sum(mass*(lp-normalized(z[j])))))
        for (a,b),v in bounds.items():
            x=arr[a][j].astype(float);y=arr[b][j].astype(float)
            v.append(opened_bounds(ts,x,y,part[a],part[b]))
    return dict(row_kl=vals,means={n:math.fsum(v)/len(v) for n,v in vals.items()},
                bounds={a+"/"+b:mean_bounds(v) for (a,b),v in bounds.items()},
                escrow_bytes=f.stat().st_size,offline_seconds=time.perf_counter()-start)


def run(lock):
    p=HERE/"predictions.json";assert sha(p)==lock
    pred=read(p);pre=read(HERE/"preflight.json");cap=read(WORK/"capture.json");prod=read(WORK/"production.json")
    assert pred["binding"]["preflight"]==sha(HERE/"preflight.json")
    assert pred["binding"]["capture"]==sha(WORK/"capture.json") and pred["binding"]["production"]==sha(WORK/"production.json")
    docs=read(INPUTS)["dataset"]["documents"];base={};decisions={};summary={}
    for fam,group in pre["families"].items():
        names=[n for n in group["candidates"] if n not in group["errors"] and n not in cap["failures"]]
        teacher=fam+"-teacher"
        if len(names)<2 or teacher in cap["failures"]:continue
        tokens=read(WORK/fam/"tokens.json")
        for sid,i,j in scopes():
            arr,_,dig=load_candidates(WORK,fam,names,docs[i:j],cap,i)
            key=fam+"/"+sid
            t=truth(WORK/fam/"escrow"/(sid+".npy"),prod["families"][fam]["scopes"][sid]["escrow_sha256"],arr)
            t["labels"]={n:labels(WORK,fam,n,tokens,cap["models"][n],range(i,j)) for n in [*names,teacher]}
            t["candidate_sha256"]=dig;base[key]=t
    for key,r in pred["tasks"].items():
        if r["status"]!="ok":decisions[key]=r;continue
        t=base[key.rsplit("/",1)[0]];names=r["names"]
        assert all(r["candidate_sha256"][n]==t["candidate_sha256"][n] for n in names)
        vals={n:t["means"][n] for n in names};winner=best(vals)
        costs={n:x-vals[winner] for n,x in vals.items()}
        adeq={n for n,x in costs.items() if x<=GAMMA}
        # Independent outward brackets establish membership even near gamma.
        for n in names:
            ups=[];lows=[]
            for m in names:
                if m==n:continue
                lo,hi=t["bounds"]["/".join(sorted([n,m]))]
                if n>m:lo,hi=-hi,-lo
                assert lo<=vals[n]-vals[m]<=hi
                ups.append(hi);lows.append(lo)
            assert (max(ups)<=GAMMA) if n in adeq else (max(lows)>GAMMA)
        for s in [r["direct"],*r["progressive"]["trace"].values()]:
            for pair,x in s["pairs"].items():
                l,h=t["bounds"][pair];lo,hi=x["interval"]
                assert lo<=l<=h<=hi
            assert all(n in adeq for n in s["adequate"])
        stage=str(r["progressive"]["bits"])
        picks=dict(r["metadata"],qeval=r["qeval"]["pick"],stock=r["stock"]["pick"],direct=r["direct"]["pick"],
                   certified=r["progressive"]["pick"],matched_midpoint=r["midpoints"][stage]["pick"])
        picks.update({"fixed_midpoint_"+k:v["pick"] for k,v in r["midpoints"].items()})
        out={n:dict(pick=x,regret=costs.get(x),material=(x not in adeq) if x else None,
                    word_hits=t["labels"][x]["word_hits"] if x else None,
                    mean_word_nll=t["labels"][x]["mean_word_nll"] if x else None,
                    documents=t["labels"][x]["documents"] if x else None) for n,x in picks.items()}
        decisions[key]=dict(status="ok",strict_winner=winner,strict_ties=[n for n in names if vals[n]==vals[winner]],
                            adequate=sorted(adeq),lowest_word_nll=best({n:t["labels"][n]["mean_word_nll"] for n in names}),
                            policies=out,contingent_pick=picks["certified"] or winner,
                            extra_bytes=0 if picks["certified"] else t["escrow_bytes"])
    for group in ["primary_triple","primary_binary","secondary_triple","secondary_binary"]:
        chosen={k:v for k,v in decisions.items() if
                ("primary" in group)==("-" not in k.split("/")[1]) and ("triple" in group)==k.endswith("/all")}
        ok={k:v for k,v in chosen.items() if v["status"]=="ok"}
        tab={}
        for policy in next((v["policies"] for v in ok.values()),{}):
            records=[v["policies"][policy] for v in ok.values()]
            releases=[x for x in records if x["pick"]]
            tab[policy]=dict(released=len(releases),abstain=len(records)-len(releases),
                             mistakes=sum(x["material"] for x in releases),strict_hits=sum(v["policies"][policy]["pick"] in v["strict_ties"] for v in ok.values()),
                             mean_regret=math.fsum(x["regret"] for x in releases)/len(releases) if releases else None,
                             mean_word_nll=math.fsum(x["mean_word_nll"] for x in releases)/len(releases) if releases else None,
                             word_hits=sum(x["word_hits"] for x in releases),documents=sum(x["documents"] for x in releases))
        fixed=[k for k in tab if k.startswith("priority/")]
        meta=fixed+[k for k in ("largest_file","smallest_file","documented_imatrix","explicit_i1") if k in tab]
        rank=lambda k:(tab[k]["mistakes"],tab[k]["mean_regret"],k)
        best_fixed=min(fixed,key=rank) if fixed else None;best_meta=min(meta,key=rank) if meta else None
        corr={}
        for policy in tab:
            corrected=[k for k,v in ok.items() if v["policies"][policy]["material"] and v["policies"]["certified"]["material"] is False]
            corr[policy]=dict(number=len(corrected),checkpoints=sorted({k.split("/")[0] for k in corrected}),keys=corrected)
        billing={}
        for method,label in [("progressive","certified"),("direct","direct"),("stock","stock"),("qeval","qeval")]:
            records=[pred["tasks"][k] for k in ok]
            billing[label]=dict(teacher_bytes=sum(r[method].get("teacher_bytes",r[method].get("bytes",0)) for r in records),
                                seconds=math.fsum(r[method]["seconds"]+(r["common_seconds"] if method=="qeval" else 0.) for r in records))
        summary[group]=dict(registered=len(chosen),complete=len(ok),policies=tab,best_fixed_by_kl=best_fixed,best_metadata_by_kl=best_meta,
                            best_fixed_by_nll=min(fixed,key=lambda k:(tab[k]["mean_word_nll"],k)) if fixed else None,
                            in_budget_corrections=corr,billing=billing)
    primary=summary["primary_triple"];policies=primary["policies"];billing=primary["billing"]
    if policies:
        fixed=primary["best_fixed_by_kl"];nll=primary["best_fixed_by_nll"]
        corrected=primary["in_budget_corrections"]
        common=set(corrected["qeval"]["keys"]) & set(corrected[fixed]["keys"])
        full=primary["complete"]==primary["registered"]==policies["certified"]["released"]
        primary["claims"]=dict(
            common_corrected_keys=sorted(common),
            common_corrected_checkpoints=sorted({k.split("/")[0] for k in common}),
            repeated_correction=(full and policies["certified"]["mistakes"]==0 and
                                 all(len(corrected[k]["checkpoints"])>=2 for k in ("qeval",fixed))),
            paired_common_repeated=(full and len({k.split("/")[0] for k in common})>=2),
            fewer_total_bytes=billing["certified"]["teacher_bytes"]<billing["direct"]["teacher_bytes"],
            no_more_local_seconds=billing["certified"]["seconds"]<=billing["direct"]["seconds"],
            observed_deployment_improved=(full and all(
                policies["certified"]["mean_word_nll"]<policies[k]["mean_word_nll"] and
                policies["certified"]["word_hits"]>=policies[k]["word_hits"] for k in ("qeval",nll))))
    save(HERE/"results.json",dict(predictions_sha256=lock,scope_truth=base,decisions=decisions,summary=summary))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--prediction-sha256",required=True)
    run(parser.parse_args().prediction_sha256.lower())

