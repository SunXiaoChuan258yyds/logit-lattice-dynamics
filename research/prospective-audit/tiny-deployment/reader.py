"""Evaluate fixed candidate arrays from public packets. No teacher array is opened."""
import argparse
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import struct
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
AUDIT=HERE.parent
REPO=AUDIT.parents[1]
BASE=REPO.parent
sys.path[:0]=[str(AUDIT/"native/max_condition"),str(AUDIT/"native"),str(AUDIT),str(REPO/"experiments")]
from market_score import certified_softmax
from native_intervals import WIDTHS
from panel_io import WIRE, UNIT_BITS, digest, lower_mean
from panel_reader import load_public, raw_consumer
from peak_support import PeakBox, contrast_with_partitions, pair_from_parts
from progressive import unpack_part
from released_readers import read_packet

GAMMA=1e-4


def save(path,obj):
    path.write_bytes((json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode())


def certify(bounds,names,default):
    upper={n:0. for n in names}
    for key,(lo,hi) in bounds.items():
        a,b=key.split("/")
        if lo>hi: raise ValueError("Disjoint certificate enclosures")
        upper[a]=max(upper[a],hi)
        upper[b]=max(upper[b],-lo)
    good=[n for n in sorted(names) if upper[n]<=GAMMA]
    best=min(good,key=lambda n:(upper[n],n)) if good else None
    return {"upper_regret":upper,"adequate":good,"pick":default if default in good else best,
            "pick_without_default":best}


def prepare(arrays,nrows):
    pairs=list(combinations(sorted(arrays),2))
    result=[]
    for i in range(nrows):
        rows={n:z[i].astype(float) for n,z in arrays.items()}
        partitions={n:certified_softmax(row)[2] for n,row in rows.items()}
        result.append({a+"/"+b:contrast_with_partitions(rows[a],rows[b],partitions[a],partitions[b])
                        for a,b in pairs})
    return result


def evaluate(headers,codes,bits,prepared):
    cols={}
    for h,code,parts in zip(headers,codes,prepared):
        box=PeakBox(h[0],code,bits)
        for key,(d,offset) in parts.items():
            cols.setdefault(key,[]).append(pair_from_parts(box,d,offset))
    return {key:[lower_mean([v[0] for v in rows],False),lower_mean([v[1] for v in rows],True)]
            for key,rows in cols.items()}


def progressive(folder,man,cell,n,v,parts,names,default):
    prev={}
    begin=time.perf_counter()
    with (folder/cell["progressive_file"]).open("rb") as stream:
        acc=hashlib.sha256()
        def take(k):
            raw=stream.read(k)
            if len(raw)!=k:raise EOFError("Incomplete progressive packet")
            acc.update(raw)
            return raw
        if WIRE.unpack(take(WIRE.size))!=(b"RBP1",n,v,bytes.fromhex(man["meta_sha256"])):
            raise ValueError("Wrong progressive panel header")
        headers=list(struct.iter_unpack("<ff",take(8*n)))
        codes=np.zeros((n,v),dtype="<u2")
        for width,step in zip(WIDTHS,UNIT_BITS):
            for j in range(n):
                codes[j]=(codes[j]<<step)|unpack_part(take((v*step+7)//8),step,v)
            if acc.hexdigest()!=cell["prefix_sha256"][str(width)] or stream.tell()!=cell["prefix_bytes"][str(width)]:
                raise ValueError("Prefix digest/size mismatch")
            bounds=evaluate(headers,codes,width,parts)
            if prev:
                bounds={k:[max(x[0],prev[k][0]),min(x[1],prev[k][1])] for k,x in bounds.items()}
            prev=bounds
            action=certify(bounds,names,default)
            yield width,{"intervals":bounds,**action,"native_bytes":stream.tell(),
                         "cumulative_seconds":time.perf_counter()-begin}


def direct(folder,man,cell,n,v,parts,arrays,default):
    begin=time.perf_counter()
    raw=(folder/cell["native_file"]).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=cell["native_sha256"] or WIRE.unpack_from(raw)!=(b"R16A",n,v,bytes.fromhex(man["meta_sha256"])):
        raise ValueError("Wrong native panel")
    stride=8+2*(v+v%2)
    if len(raw)!=WIRE.size+n*stride:raise ValueError("Wrong native panel size")
    offsets=[WIRE.size+j*stride for j in range(n)]
    headers=[struct.unpack_from("<ff",raw,p) for p in offsets]
    codes=[np.frombuffer(raw,dtype="<u2",count=v,offset=p+8) for p in offsets]
    io_seconds=time.perf_counter()-begin
    bounds=evaluate(headers,codes,16,parts)
    result=certify(bounds,arrays,default)
    cert_seconds=time.perf_counter()-begin
    begin=time.perf_counter()
    point={name:math.fsum(raw_consumer(z[j],headers[j],codes[j]) for j in range(n))/n
           for name,z in arrays.items()}
    return dict(result,intervals=bounds,native_bytes=len(raw),certificate_seconds=cert_seconds,io_seconds=io_seconds,
                stock_seconds=io_seconds+time.perf_counter()-begin,stock=point,stock_pick=min(point,key=lambda k:(point[k],k)))


def panel(path,qsrc):
    begin=time.perf_counter()
    folder=path/"native"
    meta,man,arrays,hashes=load_public(path/"meta.json",path,folder)
    cell=man["cells"]["simplewiki"]
    names=sorted(arrays); n=len(meta["rows"]);v=man["vocab"]
    if cell["absolute_rows"]!=list(range(48)) or n!=48 or v!=32000 or len(names)<3:
        raise ValueError("Unregistered panel")
    shared_seconds=time.perf_counter()-begin
    begin=time.perf_counter()
    q=read_packet(path,meta,"qeval",128,path/"qeval.bin",qsrc)
    docs=q["per_doc_scores"]["simplewiki"]
    score={name:math.fsum(doc[name] for doc in docs.values())/len(docs) for name in names}
    default=min(names,key=lambda k:(score[k],k))
    cheap_seconds=time.perf_counter()-begin
    begin=time.perf_counter()
    parts=prepare(arrays,n)
    prep_seconds=time.perf_counter()-begin
    stream=progressive(folder,man,cell,n,v,parts,names,default)
    stages={};first=None
    for bits,stage in stream:
        stages[str(bits)]=stage
        if stage["pick"] is not None:
            first=bits
            break
    # Offline diagnostics resume this stream only after the policy has returned its action.
    for bits,stage in stream:
        stages[str(bits)]=stage
    full=direct(folder,man,cell,n,v,parts,arrays,default)
    for k,(lo,hi) in stages["16"]["intervals"].items():
        dl,dh=full["intervals"][k]
        if lo<dl or hi>dh:raise ValueError("Prefix/full contradiction")
    return {"candidate_sha256":hashes,"meta_sha256":man["meta_sha256"],"native_manifest_sha256":digest(folder/"packet-manifest.json"),
            "candidate_array_bytes":sum((path/(n+".npy")).stat().st_size for n in names),
            "common_metadata_bytes":(path/"meta.json").stat().st_size+(folder/"packet-manifest.json").stat().st_size,
            "shared_array_verification_seconds":shared_seconds,"certificate_preparation_seconds":prep_seconds,
            "qeval":{"scores":score,"pick":default,"seconds":cheap_seconds,"bytes":q["row_stream_bytes"],"packet_sha256":q["packet_sha256"],
                     "execution":q["execution"]},"stages":stages,"first_certificate_bits":first,"planned_dense":first is None,"direct":full}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=BASE/"tiny-deployment")
    p.add_argument("--qeval-source",type=Path,default=BASE/"prospective-corpus/qeval-source.py")
    p.add_argument("--output",type=Path,default=HERE/"predictions.json")
    a=p.parse_args();res={}
    for i in range(1,9):
        name=f"panel-{i:02d}";res[name]=panel(a.work/name,a.qeval_source)
        print(name,"packet reader finished",flush=True)
    save(a.output,{"inputs_sha256":digest(HERE/"inputs.json"),"preflight_sha256":digest(HERE/"preflight.json"),
                   "reader_sha256":digest(Path(__file__)),"gamma":GAMMA,"panels":res})

