"""Dense reveal and observed-answer diagnostics after the packet-only numerical lock."""
import argparse
from collections import Counter
import hashlib
import io
import math
import time

import numpy as np

from common import *
from market_score import certified_softmax,opened_bounds
from paired_reference import normalized
from reader import choose,load_candidates,mean_bounds


def dense(path,expected,arr,names):
    begin=time.perf_counter();payload=path.read_bytes()
    if hashlib.sha256(payload).hexdigest()!=expected:raise ValueError("Changed premium teacher")
    teacher=np.load(io.BytesIO(payload),allow_pickle=False)
    if teacher.shape!=arr[names[0]].shape or teacher.dtype.str!="<f4":raise ValueError("Invalid dense shape")
    vals={n:[] for n in names};bounds=[]
    for i,row in enumerate(teacher):
        lp=normalized(row);mass=np.exp(lp);ts=certified_softmax(row);a,b=[arr[n][i].astype(float) for n in names]
        bounds.append(opened_bounds(ts,a,b,certified_softmax(a)[2],certified_softmax(b)[2]))
        for n,z in zip(names,(a,b)):
            vals[n].append(float(np.sum(mass*(lp-normalized(z)))))
    means={n:math.fsum(s)/len(s) for n,s in vals.items()}; pick=min(names,key=lambda n:(means[n],n))
    limits=mean_bounds(bounds);truth=choose(limits,names,pick)
    return {"means":means,"interval":limits,"point_winner":pick,"adequate":truth["adequate"],
            "regrets":{n:v-means[pick] for n,v in means.items()},"fallback_pick":pick if pick in truth["adequate"] else None,
            "row_kl":vals,"row_intervals":bounds,"seconds":time.perf_counter()-begin,"teacher_bytes":len(payload)}


def labels(work,fam,name,tokens,model,sl):
    real=model["alias_of"] or name;rows=[]
    for k in sl:
        row=tokens[k]
        if not row["aligned"]:continue
        f=work/fam/"capture"/real/(str(row["index"])+".npy")
        raw=f.read_bytes();assert hashlib.sha256(raw).hexdigest()==model["array_sha256"][k]
        z=np.load(io.BytesIO(raw),allow_pickle=False);lab=np.array(row["full"][len(row["context"]):])
        assert len(lab)==len(z) and len(lab)>0
        lp=normalized(z);v=float(-np.sum(lp[np.arange(len(lab)),lab]));matches=bool(np.array_equal(np.argmax(z,axis=1),lab))
        rows.append((v,len(lab),matches))
    if not rows:return {"documents":0,"held_out_tokens":0}
    total=math.fsum(r[0] for r in rows);count=sum(r[1] for r in rows);hits=sum(r[2] for r in rows)
    return {"documents":len(rows),"held_out_tokens":count,"word_hits":hits,"word_accuracy":hits/len(rows),
            "mean_word_nll":total/len(rows),"word_perplexity":math.exp(total/len(rows)),"token_nll":total/count}


def outcomes(f,t):
    q=f["qeval"];cheap=q["pick"];direct=f["direct"];good=t["adequate"];r=t["regrets"]
    if any((r[n]<=GAMMA)!=(n in good) for n in r):raise ArithmeticError("Near-boundary dense outcome")
    primary=f["dual"];final=primary["pick"];contingent=final or t["fallback_pick"]
    return {"qeval_pick":cheap,"qeval_regret":r[cheap],"primary_pick":final,"primary_regret":r.get(final),
            "stock_pick":direct["stock_pick"],"stock_regret":r[direct["stock_pick"]],
            "contingent_pick":contingent,"contingent_regret":r.get(contingent),
            "events":{"qeval_strict_error":cheap!=t["point_winner"],"qeval_material_error":cheap not in good,
                      "stock_material_error":direct["stock_pick"] not in good,"above_four":primary["first_bits"]!=4,
                      "adequate_default_withheld_at_four":cheap in good and cheap not in primary["stages"]["4"]["adequate"],
                      "changed_adequate":final is not None and final!=cheap and cheap in good,
                      "in_budget_material_correction":cheap not in good and final in good,
                      "in_budget_bad_release":final is not None and final not in good,"in_budget_good_release":final in good,
                      "in_budget_abstain":final is None,"unnecessary_escalation":cheap in good and primary["first_bits"]!=4,
                      "extra_purchase":final is None,"extra_material_correction":final is None and cheap not in good and contingent in good,
                      "contingent_unresolved":contingent is None,"contingent_bad_release":contingent is not None and contingent not in good,
                      "maximum_only_abstain":f["maximum"]["pick"] is None,"direct_abstain":direct["pick"] is None},
            "teacher_bytes":{"qeval_only":q["bytes"],"stock_only":direct["bytes"],"maximum":q["bytes"]+f["maximum"]["native_bytes"],
                        "primary":q["bytes"]+primary["native_bytes"],"direct":q["bytes"]+direct["bytes"],
                        "extra_if_needed":t["teacher_bytes"] if final is None else 0,
                        "with_extra":q["bytes"]+primary["native_bytes"]+(final is None)*t["teacher_bytes"]},
            "seconds":{"qeval_only":f["common_seconds"]+q["seconds"],"stock_only":f["common_seconds"]+direct["stock_seconds"],
                        "maximum":f["common_seconds"]+f["preparation_seconds"]+q["seconds"]+f["maximum"]["native_seconds"],
                        "primary":f["common_seconds"]+f["preparation_seconds"]+q["seconds"]+primary["native_seconds"],
                        "direct":f["common_seconds"]+f["preparation_seconds"]+q["seconds"]+direct["seconds"],
                        "extra_if_needed":t["seconds"] if final is None else 0}}


def run(work,lock):
    file=HERE/"predictions.json";assert sha(file)==lock
    pred=read(file);cap=read(work/"capture.json");prod=read(work/"production.json");result={}
    docs=read(HERE/"inputs.json")["dataset"]["documents"]
    for task,r in pred["tasks"].items():
        if r["status"]!="ok":result[task]=r;continue
        family=task.split("/")[0];tokens=read(work/family/"tokens.json");seven={}
        for sid,i,j in frames():
            f=r["scopes"][sid];names=f["names"];arr,_,cs=load_candidates(work,family,names,docs[i:j],cap,i)
            assert cs==f["candidate_sha256"]
            t=dense(work/family/"escrow"/(sid+".npy"),prod["families"][family]["scopes"][sid]["escrow_sha256"],arr,names)
            center=t["means"][names[0]]-t["means"][names[1]];l,h=t["interval"];assert l<=center<=h
            for x in [f["direct"],*f["dual"]["stages"].values(),*f["maximum"]["stages"].values()]:
                L,H=x["interval"];assert L<=l<=h<=H
            o=outcomes(f,t);assert o["teacher_bytes"]["primary"]<=f["cap"]
            diagnostics={n:labels(work,family,n,tokens,cap["models"][n],range(i,j)) for n in [*names,family+"-teacher"]}
            seven[sid]={"truth":t,"outcomes":o,"observed_answer":diagnostics}
        result[task]={"status":"ok","scopes":seven}
    summary={}
    for level in ("primary","secondary"):
        vals=[s["outcomes"] for x in result.values() if x["status"]=="ok" for sid,s in x["scopes"].items() if (sid=="primary")== (level=="primary")]
        sums={}
        for field in ("events","teacher_bytes","seconds"):
            c=Counter()
            for o in vals:c.update(o[field])
            sums[field]=dict(c)
        summary[level]=dict(sums,complete=len(vals),registered=4 if level=="primary" else 32)
    save(HERE/"results.json",{"predictions_sha256":lock,"tasks":result,"summary":summary})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--work",type=Path,default=WORK);p.add_argument("--prediction-sha256",required=True)
    a=p.parse_args();run(a.work,a.prediction_sha256.lower())

