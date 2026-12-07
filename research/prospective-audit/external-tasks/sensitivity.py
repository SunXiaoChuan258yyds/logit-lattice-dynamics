"""Leave-one-document and leave-one-window robustness, separately for public packets and dense reveal."""
import argparse
from collections import Counter
import hashlib
import math
import struct
import time

import numpy as np
from common import *
from normalizer import bounds_from_codes,header_mass,header_radius
from panel_io import WIRE
from peak_support import PeakBox,pair_from_parts
from reader import combine,load_candidates,mean_bounds,prepare


def classify(lo,hi):
    sign="positive" if lo>0 else "negative" if hi<0 else "zero" if lo==hi==0 else "unresolved"
    band="above" if lo>GAMMA else "below" if hi< -GAMMA else "within" if lo>=-GAMMA and hi<=GAMMA else "unresolved"
    return sign,band


def deletions(docs,row_intervals,row_points=None):
    assert len(row_intervals)==len(docs)==96
    report={}
    for kind,groups in (("delete_document",[[i] for i in range(96)]),("delete_window",[list(range(12*j,12*j+12)) for j in range(8)])):
        values=[];signs=Counter();bands=Counter()
        for g in groups:
            keep=[i for i in range(96) if i not in g]
            lo,hi=mean_bounds([row_intervals[i] for i in keep]);s,b=classify(lo,hi);signs[s]+=1;bands[b]+=1
            rec={"removed_indices":[docs[i]["index"] for i in g],"kept":len(keep),"interval":[lo,hi],"sign":s,"band":b}
            if row_points is not None:
                x=math.fsum(row_points[i] for i in keep)/len(keep);assert lo<=x<=hi;rec["center"]=x
            values.append(rec)
        report[kind]={"runs":values,"sign_counts":dict(signs),"band_counts":dict(bands),
                      "minimum_interval":[min(v["interval"][i] for v in values) for i in range(2)],
                      "maximum_interval":[max(v["interval"][i] for v in values) for i in range(2)]}
        if row_points is not None:
            report[kind]["point_range"]=[min(v["center"] for v in values),max(v["center"] for v in values)]
    return report


def run(work,mode,lock):
    docs=read(HERE/"inputs.json")["dataset"]["documents"]
    p=read(HERE/"predictions.json");report={}
    dense=None;cap=None
    if mode=="packets":cap=read(work/"capture.json")
    else:
        if not lock or sha(HERE/"sensitivity-predictions.json")!=lock:raise ValueError("Secondary numerical lock digest required")
        dense=read(HERE/"results.json")
    for task,x in p["tasks"].items():
        if x["status"]!="ok":report[task]=x;continue
        case=x["scopes"]["primary"];names=case["names"];fam=task.split("/")[0];points=None;extra={}
        if mode=="packets":
            start=time.perf_counter();arr,cbytes,_=load_candidates(work,fam,names,docs,cap,0);parts=prepare(arr,names)
            scope=work/fam/"packets/primary";m=read(scope/"manifest.json");raw=(scope/"native.bin").read_bytes()
            assert hashlib.sha256(raw).hexdigest()==m["native_sha256"] and WIRE.unpack_from(raw)==(b"R16A",96,m["v"],bytes.fromhex(m["meta"]))
            v=m["v"];stride=8+2*(v+v%2);radius=header_radius(6e-6,1e-7,v);intervals=[];missing={}
            for j in range(96):
                i=WIRE.size+j*stride;h=struct.unpack_from("<ff",raw,i);w=np.frombuffer(raw,"<u2",v,i+8)
                simple=pair_from_parts(PeakBox(h[0],w,16),*parts[j])
                try:
                    limits,_=bounds_from_codes(h[0],w,16,arr[names[0]][j],arr[names[1]][j],{"mass":header_mass(h[1],radius)})
                    intervals.append(combine(limits["mass"],simple))
                except (ValueError,ArithmeticError) as exc:missing[str(j)]=str(exc);intervals.append(simple)
            extra={"teacher_bytes":len(raw),"candidate_bytes":cbytes,"seconds":time.perf_counter()-start,"mass_unavailable":missing}
        else:
            truth=dense["tasks"][task]["scopes"]["primary"]["truth"];intervals=truth["row_intervals"]
            points=[a-b for a,b in zip(truth["row_kl"][names[0]],truth["row_kl"][names[1]])]
            frozen=read(HERE/"sensitivity-predictions.json")["tasks"][task]["row_intervals"]
            assert all(A<=a<=x<=b<=B for (A,B),(a,b),x in zip(frozen,intervals,points))
        report[task]={"files":names,"row_ids":[d["index"] for d in docs],"row_intervals":intervals,
                      "deletions":deletions(docs,intervals,points),**extra}
        if points is not None:report[task]["row_differences"]=points
    out="sensitivity-predictions.json" if mode=="packets" else "sensitivity-results.json"
    save(HERE/out,{"registration":sha(HERE/"SENSITIVITY.md"),"policy_predictions":sha(HERE/"predictions.json"),"secondary_prediction_lock":lock,"tasks":report})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("packets","truth"));p.add_argument("--work",type=Path,default=WORK)
    p.add_argument("--sensitivity-sha256");a=p.parse_args();run(a.work,a.mode,a.sensitivity_sha256)

