"""Packet-only release decisions. Opens candidate logits, native packets and qeval records."""
import argparse
import hashlib
import io
import itertools
import math
import struct
import time

import numpy as np

from common import *
from market_score import certified_softmax
from native_intervals import WIDTHS
from normalizer import bounds_from_codes,header_mass,header_radius
from panel_io import WIRE,UNIT_BITS,lower_mean
from panel_reader import raw_consumer
from peak_support import PeakBox,contrast_with_partitions,pair_from_parts
from progressive import unpack_part
from released_readers import qeval


def choose(bounds,names,cheap):
    lo,hi=bounds
    if lo>hi:raise ArithmeticError("Empty contrast enclosure")
    regrets={names[0]:max(0.,hi),names[1]:max(0.,-lo)}
    good=[k for k in names if regrets[k]<=GAMMA]
    return {"interval":list(bounds),"adequate":good,"pick":cheap if cheap in good else (good[0] if good else None)}


def combine(b,a):
    if a is None:return b
    return [max(a[0],b[0]),min(a[1],b[1])]


def mean_bounds(rows):
    return [lower_mean([r[0] for r in rows],False),lower_mean([r[1] for r in rows],True)]


def load_candidates(work,fam,names,docs,cap,i):
    arr={};size=0;dig={}
    for name in names:
        m=cap["models"][name];real=m["alias_of"] or name
        if real.endswith("teacher") or not real.startswith(fam+"-"):raise ValueError("Invalid candidate source")
        output=[];h=hashlib.sha256()
        for j,doc in enumerate(docs):
            p=work/fam/"capture"/real/(str(doc["index"])+".npy")
            raw=p.read_bytes();size+=len(raw);h.update(raw)
            assert hashlib.sha256(raw).hexdigest()==m["array_sha256"][i+j]
            z=np.load(io.BytesIO(raw),allow_pickle=False)[0].copy()
            assert np.isfinite(z).all() and z.dtype.str=="<f4"
            output.append(z)
        arr[name]=np.stack(output);dig[name]=h.hexdigest()
    return arr,size,dig


def point(path,manifest,arr,qsrc):
    begin=time.perf_counter();torch,api=qeval(qsrc)
    raw=path.read_bytes();n=manifest["n"];width=128
    assert len(raw)==n*1540 and hashlib.sha256(raw).hexdigest()==manifest["qeval_sha256"]
    f=io.BytesIO(raw);values={k:[] for k in arr}
    for i in range(n):
        ids=np.frombuffer(f.read(width*8),"<i8").copy()
        lp=np.frombuffer(f.read(width*4),"<f4").copy()
        tail=np.frombuffer(f.read(4),"<f4").copy().reshape(())
        head=api["CachedPosition"](*[torch.from_numpy(v).unsqueeze(0) for v in (ids,lp,tail)])
        for name,z in arr.items():
            val,_=api["topk_kl"](head,torch.from_numpy(z[i].copy()).unsqueeze(0).log_softmax(-1))
            values[name].append(float(val.item()))
    avg={k:math.fsum(v)/n for k,v in values.items()}
    return {"means":avg,"pick":min(avg,key=lambda k:(avg[k],k)),"seconds":time.perf_counter()-begin,"bytes":len(raw)}


def prepare(arr,names):
    pair=[]
    for a,b in zip(arr[names[0]],arr[names[1]]):
        za=certified_softmax(a)[2];zb=certified_softmax(b)[2]
        pair.append(contrast_with_partitions(a.astype(float),b.astype(float),za,zb))
    return pair


def evaluate(headers,codes,width,arr,names,parts,use_mass,cheap,previous=None):
    simple=[]
    for h,w,p in zip(headers,codes,parts):
        simple.append(pair_from_parts(PeakBox(h[0],w,width),*p))
    limited=combine(mean_bounds(simple),previous);trace=choose(limited,names,cheap)
    trace["mass_requested"]=False;trace["mass_unavailable_rows"]={};trace["maximum_only_before_mass"]=list(limited)
    if not use_mass or width<12 or trace["pick"] is not None:return trace
    trace["mass_requested"]=True; row_bounds=[];radius=header_radius(6e-6,1e-7,len(codes[0]))
    for j,(h,w) in enumerate(zip(headers,codes)):
        try:
            box=header_mass(h[1],radius)
            r,_=bounds_from_codes(h[0],w,width,arr[names[0]][j],arr[names[1]][j],{"two":box})
            row_bounds.append(combine(simple[j],r["two"]))
        except (ArithmeticError,ValueError) as exc:
            trace["mass_unavailable_rows"][str(j)]=str(exc);row_bounds.append(simple[j])
    trace.update(choose(combine(mean_bounds(row_bounds),limited),names,cheap))
    return trace


def prefix(path,m,arr,names,parts,cheap,dual):
    start=time.perf_counter();n,v=m["n"],m["v"]
    rows={};first=None;prev=None;acc=hashlib.sha256()
    with path.open("rb") as f:
        def take(k):
            raw=f.read(k)
            if len(raw)!=k:raise EOFError("Incomplete paid prefix")
            acc.update(raw);return raw
        if WIRE.unpack(take(WIRE.size))!=(b"RBP1",n,v,bytes.fromhex(m["meta"])):raise ValueError("Bad prefix panel")
        headers=list(struct.iter_unpack("<ff",take(8*n)));codes=np.zeros((n,v),dtype="<u2")
        def stages():
            nonlocal prev
            for bits,step in zip(WIDTHS,UNIT_BITS):
                for j in range(n):codes[j]=(codes[j]<<step)|unpack_part(take((v*step+7)//8),step,v)
                receipt=m["prefix"][str(bits)]
                if f.tell()!=receipt["bytes"] or acc.hexdigest()!=receipt["sha256"]:raise ValueError("Bad prefix digest")
                result=evaluate(headers,codes,bits,arr,names,parts,dual,cheap,prev);prev=result["interval"]
                yield bits,dict(result,bytes=f.tell(),seconds=time.perf_counter()-start)
        stream=stages()
        for bits,x in stream:
            rows[str(bits)]=x
            if x["pick"] is not None:first=bits;break
        # Further rows belong to the diagnostic table after the release or abstention time.
        for bits,x in stream:rows[str(bits)]=x
    final=rows[str(first or 16)]
    return {"stages":rows,"first_bits":first,"pick":final["pick"],"native_bytes":final["bytes"],"native_seconds":final["seconds"]}


def direct(path,m,arr,names,parts,cheap):
    start=time.perf_counter();raw=path.read_bytes();n,v=m["n"],m["v"];stride=8+2*(v+v%2)
    if len(raw)!=44+n*stride or hashlib.sha256(raw).hexdigest()!=m["native_sha256"]:raise ValueError("Bad native packet")
    if WIRE.unpack_from(raw)!=(b"R16A",n,v,bytes.fromhex(m["meta"])):raise ValueError("Bad native header")
    offsets=[44+i*stride for i in range(n)]
    headers=[struct.unpack_from("<ff",raw,i) for i in offsets]
    codes=[np.frombuffer(raw,"<u2",v,i+8) for i in offsets]
    io_time=time.perf_counter()-start
    result=evaluate(headers,codes,16,arr,names,parts,True,cheap)
    result.update(seconds=time.perf_counter()-start,bytes=len(raw))
    start=time.perf_counter()
    stock={k:math.fsum(raw_consumer(z[j],headers[j],codes[j]) for j in range(n))/n for k,z in arr.items()}
    result.update(stock=stock,stock_pick=min(stock,key=lambda x:(stock[x],x)),stock_seconds=io_time+time.perf_counter()-start)
    return result


def run(work,qsrc):
    pre=read(HERE/"preflight.json");cap=read(work/"capture.json");prod=read(work/"production.json")
    docs=read(HERE/"inputs.json")["dataset"]["documents"];result={}
    for task,info in pre["tasks"].items():
        fam,fmt=task.split("/");names=info["files"];reasons=list(info["reasons"])
        reasons+=["capture "+n+": "+cap["failures"][n] for n in [fam+"-teacher",*names] if n in cap["failures"]]
        if reasons:result[task]={"status":"failed","reasons":reasons};continue
        res={}
        for sid,i,j in frames():
            folder=work/fam/"packets"/sid;start=time.perf_counter()
            m=read(folder/"manifest.json")
            assert sha(folder/"manifest.json")==prod["families"][fam]["scopes"][sid]["manifest_sha256"] and sha(folder/"meta.json")==m["meta"]
            arr,cbytes,cdig=load_candidates(work,fam,names,docs[i:j],cap,i);common=time.perf_counter()-start
            default=point(folder/"qeval.bin",m,arr,qsrc);cheap=default["pick"]
            start=time.perf_counter();parts=prepare(arr,names);prep=time.perf_counter()-start
            mx=prefix(folder/"prefix.bin",m,arr,names,parts,cheap,False)
            both=prefix(folder/"prefix.bin",m,arr,names,parts,cheap,True)
            full=direct(folder/"native.bin",m,arr,names,parts,cheap)
            res[sid]={"names":names,"n":m["n"],"v":m["v"],"qeval":default,"maximum":mx,"dual":both,"direct":full,
                      "candidate_bytes":cbytes,"candidate_sha256":cdig,"common_seconds":common,"preparation_seconds":prep,
                      "cap":default["bytes"]+full["bytes"],"public_metadata_bytes":(folder/"manifest.json").stat().st_size+(folder/"meta.json").stat().st_size}
        result[task]={"status":"ok","tensor_alias":info["equal_named_tensors"],"scopes":res}
        print(task,"packet decisions frozen",flush=True)
    save(HERE/"predictions.json",{"preflight":sha(HERE/"preflight.json"),"inputs":sha(HERE/"inputs.json"),"reader":sha(Path(__file__)),
                                  "gamma":GAMMA,"tasks":result})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=WORK);p.add_argument("--qeval-source",type=Path,default=BASE/"prospective-corpus/qeval-source.py")
    a=p.parse_args();run(a.work,a.qeval_source)

