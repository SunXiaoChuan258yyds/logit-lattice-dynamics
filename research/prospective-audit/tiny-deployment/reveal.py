"""Open dense teacher rows only after the public packet forecast digest has been sealed."""
import argparse
import hashlib
import io
from itertools import combinations
import json
import math
from pathlib import Path
import time

import numpy as np
from reader import BASE,GAMMA,HERE,certify,digest,lower_mean,save
from market_score import certified_softmax,opened_bounds
from paired_reference import normalized


def dense(path,forecast):
    begin=time.perf_counter()
    raw=(path/"teacher.npy").read_bytes()
    man=json.loads((path/"native/packet-manifest.json").read_bytes())
    if hashlib.sha256(raw).hexdigest()!=man["teacher_sha256"]:raise ValueError("Teacher array differs from producer")
    teacher=np.load(io.BytesIO(raw),allow_pickle=False)
    names=sorted(forecast["candidate_sha256"]); scores={n:[] for n in names}
    cand={}
    for n in names:
        if n=="teacher" or Path(n).name!=n:raise ValueError("Invalid candidate ID")
        p=path/(n+".npy")
        data=p.read_bytes()
        if hashlib.sha256(data).hexdigest()!=forecast["candidate_sha256"][n]:raise ValueError("Changed candidate")
        cand[n]=np.load(io.BytesIO(data),allow_pickle=False)
    if teacher.shape!=(48,32000) or teacher.dtype.str!="<f4" or any(z.shape!=teacher.shape or z.dtype!=teacher.dtype for z in cand.values()):
        raise ValueError("Wrong dense data shape")
    pairs=list(combinations(names,2));bounds={a+"/"+b:[] for a,b in pairs}
    for i,row in enumerate(teacher):
        lp=normalized(row); p=np.exp(lp)
        st=certified_softmax(row)
        vals={n:z[i].astype(float) for n,z in cand.items()}
        parts={n:certified_softmax(v)[2] for n,v in vals.items()}
        for n,v in vals.items():
            scores[n].append(float(np.sum(p*(lp-normalized(v)))))
        for a,b in pairs:
            bounds[a+"/"+b].append(opened_bounds(st,vals[a],vals[b],parts[a],parts[b]))
    mean={n:math.fsum(v)/len(v) for n,v in scores.items()}
    pair={k:[lower_mean([x[0] for x in v],False),lower_mean([x[1] for x in v],True)] for k,v in bounds.items()}
    optimum=min(names,key=lambda n:(mean[n],n))
    level=certify(pair,names,optimum)
    checked=level["upper_regret"][optimum]<=GAMMA
    sec=time.perf_counter()-begin
    # Scientific cross-checks are separated from the timed dense fallback decision.
    for a,b in pairs:
        key=a+"/"+b;lo,hi=pair[key];center=mean[a]-mean[b]
        if not lo<=center<=hi:raise ValueError("Dense midpoint outside independent dense enclosure")
        for report in [*forecast["stages"].values(),forecast["direct"]]:
            L,H=report["intervals"][key]
            if not L<=lo<=hi<=H:raise ValueError("Dense enclosure escapes a packet certificate")
    return {"means":mean,"strict_point_winner":optimum,"regrets":{n:v-mean[optimum] for n,v in mean.items()},
            "doc_means":{n:np.asarray(v).reshape(12,4).mean(axis=1).tolist() for n,v in scores.items()},
            "dense_intervals":pair,"upper_regret":level["upper_regret"],"adequate":level["adequate"],
            "fallback_pick":optimum if checked else None,"teacher_bytes":len(raw),"seconds":sec}


def outcomes(f,t):
    q=f["qeval"]; cheap=q["pick"];r=t["regrets"]
    if any((r[n]<=GAMMA)!=(n in t["adequate"]) for n in r):
        raise ArithmeticError("An outcome crosses the numerical tolerance boundary")
    width=f["first_certificate_bits"]
    last=f["stages"][str(width or 16)];full=f["direct"]
    chosen=last["pick"] if width is not None else t["fallback_pick"]
    direct=full["pick"] or t["fallback_pick"]
    fh=width is None;dh=full["pick"] is None;cheap_ok=cheap in t["adequate"]
    shared=f["shared_array_verification_seconds"];prep=f["certificate_preparation_seconds"]
    return {"qeval_regret":r[cheap],"stock_regret":r[full["stock_pick"]],"strict_winner":t["strict_point_winner"],
            "primary_pick":chosen,"direct_pick":direct,"primary_regret":r.get(chosen),"direct_regret":r.get(direct),
            "events":{"qeval_material_error":not cheap_ok,"stock_material_error":full["stock_pick"] not in t["adequate"],
                      "beyond_four_bits":width!=4,"dense_fallback":fh,"direct_dense_fallback":dh,
                      "qeval_withheld_at_four":cheap not in f["stages"]["4"]["adequate"],
                      "adequate_qeval_withheld_at_four":cheap_ok and cheap not in f["stages"]["4"]["adequate"],
                      "adequate_qeval_escalated_beyond_four":cheap_ok and width!=4,
                      "changed_adequate_qeval":chosen is not None and chosen!=cheap and cheap_ok,
                      "corrected_material_qeval":not cheap_ok and chosen in t["adequate"],
                      "primary_unresolved":chosen is None,"primary_material_error":chosen is not None and chosen not in t["adequate"],
                      "direct_unresolved":direct is None,"direct_material_error":direct is not None and direct not in t["adequate"]},
            "teacher_bytes":{"qeval_only":q["bytes"],"stock_only":full["native_bytes"],
                             "progressive_native_only":last["native_bytes"],"direct_native_only":full["native_bytes"],
                             "primary":q["bytes"]+last["native_bytes"]+t["teacher_bytes"]*fh,
                             "direct":q["bytes"]+full["native_bytes"]+t["teacher_bytes"]*dh},
            "seconds":{"qeval_only":q["seconds"],"stock_only":shared+full["stock_seconds"],
                       "progressive_native_only":shared+prep+last["cumulative_seconds"],
                       "direct_native_only":shared+prep+full["certificate_seconds"],
                       "primary":q["seconds"]+shared+prep+last["cumulative_seconds"]+fh*t["seconds"],
                       "direct":q["seconds"]+shared+prep+full["certificate_seconds"]+dh*t["seconds"]}}


if __name__=="__main__":
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--work",type=Path,default=BASE/"tiny-deployment")
    cmd.add_argument("--predictions",type=Path,default=HERE/"predictions.json")
    cmd.add_argument("--prediction-sha256",required=True)
    cmd.add_argument("--output",type=Path,default=HERE/"results.json")
    a=cmd.parse_args()
    if digest(a.predictions)!=a.prediction_sha256.lower():raise ValueError("Prediction lock digest differs")
    f=json.loads(a.predictions.read_bytes());truth={};act={}
    for name,v in f["panels"].items():
        t=dense(a.work/name,v);truth[name]=t;act[name]=outcomes(v,t)
    def totals(col):return {k:sum(p[col][k] for p in act.values()) for k in next(iter(act.values()))[col]}
    save(a.output,{"prediction_sha256":digest(a.predictions),"counts_out_of_8":totals("events"),
                   "total_teacher_bytes":totals("teacher_bytes"),"total_seconds":totals("seconds"),
                   "panels":{k:{"outcomes":act[k],"truth":v} for k,v in truth.items()}})

