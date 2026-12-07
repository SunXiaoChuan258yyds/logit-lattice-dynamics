"""Bounded search using the public F16 GGML terminal multiply and the pinned physical C++ native writer."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="4"
os.environ["OMP_NUM_THREADS"]="4"
import argparse
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import time

import numpy as np

from reader import BASE,HERE,PUBS,PublicMatrix,canonical,candidate_contrast,digest,intervals,safe_hash,unpack
from capture import DLL,WRITER,WEIGHTS,filehash,compiled_writer
from rank_hidden_control import Projection
from market_score import certified_softmax
from verified_storage import pair_sum


def fit_and_search(A,physical,writer,byte,row,cs,bits,oracle):
    native=byte[:-4]
    lo,hi=intervals(native,len(A),bits)
    scale,minimum,code=unpack(native,len(A),bits)
    finite=np.isfinite(lo)
    X=np.ascontiguousarray(A[finite])
    M=np.linalg.inv(X.T@X)
    mid=(lo[finite]+hi[finite])/2
    x0=M@(X.T@mid)
    z0=A@x0
    prob=np.exp(z0-z0.max());prob/=np.sum(prob)
    target_peak=scale*65535-16
    target_logmass=-minimum-16
    width=scale*2**(16-bits)
    states=[];directions=[];logs=[]
    for pi,pj in ((0,1),(0,2),(1,2)):
        d,off=candidate_contrast(cs[pi],cs[pj])
        grad=A.T@(prob*(d-prob@d))
        # Same hidden direction for all starts; signs target opposite outcomes of the same real submenu.
        grad=M@grad
        grms=float(np.sqrt(np.mean((X@grad)**2)))
        grad=grad/max(1e-14,grms)
        for sign in (-1,1):
            for seed in (60901,60902,60903,60904):
                noise=np.random.default_rng(seed).normal(size=len(x0));noise[-1]=0.
                noise/=max(1e-14,float(np.sqrt(np.mean((X@noise)**2))))
                states.append(x0+.03*width*noise)
                directions.append(sign*grad)
                logs.append({"pair":[PUBS[pi],PUBS[pj]],"sign":sign,"seed":seed,"calls":0,
                             "best_word_mismatches":len(A),"header_matches":0,"complete_matches":0,"material_reversals":0})
    states=np.stack(states,axis=1);directions=np.stack(directions,axis=1)
    witnesses=[]
    for step in range(32):
        # Through the same matrix and upstream release CPU DLL. Every attempted hidden vector is materialized.
        for j,record in enumerate(logs):
            h=np.asarray(states[:-1,j],dtype="<f4").reshape(1,-1)
            if not np.isfinite(h).all():raise ValueError("Nonfinite search operand")
            z=physical(h)[0]
            if not np.isfinite(z).all():raise ValueError("Nonfinite physical projection")
            words=writer(z)
            mismatch=int(np.count_nonzero((words[4:4+len(code)]>>(16-bits))!=code))
            header=words[:4].tobytes()==native[:8]
            record["calls"]+=1
            record["header_matches"]+=int(header)
            record["best_word_mismatches"]=min(record["best_word_mismatches"],mismatch)
            if header and mismatch==0:
                record["complete_matches"]+=1
                a,b=record["pair"]
                d,off=candidate_contrast(cs[PUBS.index(a)],cs[PUBS.index(b)])
                pp,e,_=certified_softmax(z)
                v=pair_sum(pp*d);err=e*np.ptp(d)+2**-35*(1+np.abs(d).max())
                interval=[float(np.nextafter(v+off[0]-err,-np.inf)),float(np.nextafter(v+off[1]+err,np.inf))]
                original=oracle[a,b]
                if (interval[0]>.0001 and original[1]<-.0001) or (interval[1]<-.0001 and original[0]>.0001):
                    record["material_reversals"]+=1
                    name=f"witness-{row['document']}-{bits}-{a}-{b}-{j}-{step}.npy"
                    np.save(HERE/"data"/name,h,allow_pickle=False)
                    witnesses.append({"file":name,"sha256":filehash(HERE/"data"/name),"interval":interval})
        # Bounded interval correction on the full vocabulary; the surrogate direction is used only for proposing operands.
        t=A@states
        residual=np.maximum(lo[:,None]-t,0.)-np.maximum(t-hi[:,None],0.)
        correction=M@(A.T@residual)
        peak=t.max(0);p=np.exp(t-peak);total=p.sum(0);p/=total
        imax=np.argmax(t,axis=0)
        peakdirs=A[imax].T
        lsdirs=A.T@p
        # Bias toward the scalar native peak and log-sum header; no dense teacher is used to propose or select a state.
        correction+=.15*(M@peakdirs)*((target_peak-peak)/np.maximum(1e-8,np.sum(peakdirs*(M@peakdirs),axis=0)))
        correction+=.15*(M@lsdirs)*((target_logmass-peak-np.log(total))/np.maximum(1e-8,np.sum(lsdirs*(M@lsdirs),axis=0)))
        states+=.8*correction+(0.008*width/(1+step)**.6)*directions
    return {"document":row["document"],"bits":bits,"starts":logs,"witnesses":witnesses}


def search(zig):
    tp=json.loads((HERE/"teacher-packets.json").read_bytes())
    cp=json.loads((HERE/"candidate-rows.json").read_bytes())
    dense=json.loads((HERE/"outcomes.json").read_bytes())
    weights=WEIGHTS/"smol135-teacher.gguf"
    mm=PublicMatrix(weights)
    A=np.column_stack((mm.rows(slice(None)),np.ones(mm.vocab)))
    physical=Projection(DLL,weights,mm.info,batch=1)
    result=[]
    try:
        with compiled_writer(WRITER,zig) as (writer,props):
            for j,r in enumerate(tp["models"]["teacher"]["rows"]):
                cs=[np.load(HERE/"data"/cp["models"][p]["rows"][j]["row"],allow_pickle=False) for p in PUBS]
                for bits in (4,6,8):
                    entry=r["bits"][str(bits)]
                    byte=safe_hash(HERE/"data"/entry["file"],entry["paid_sha256"])
                    # Frozen original signs used only after an exact physical match, never to propose a hidden state.
                    oracle={tuple(e["pair"]):e["dense"] for e in dense["decisions"] if e["document"]==r["document"] and e["bits"]==bits}
                    z=fit_and_search(A,physical,writer,byte,r,cs,bits,oracle)
                    result.append(z)
                    print(r["document"],bits,min(t["best_word_mismatches"] for t in z["starts"]),flush=True)
    finally:
        physical.close()
    return {"head_sha256":mm.info["sha256"],"cpu_dll_sha256":filehash(DLL/"ggml-cpu-alderlake.dll"),
            "writer_dll_sha256":props["row_dll_sha256"],"llvm_compiler_sha256":props["zig_sha256"],
            "interpretation":"bounded search on terminal GGML graph only; lack of matches is inconclusive", "trials":result}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--zig",type=Path,
        default=Path(tempfile.gettempdir())/"codex-progressive-zig-013/ziglang/zig.exe")
    x=p.parse_args();start=time.perf_counter();doc=search(x.zig)
    doc["elapsed_seconds"]=time.perf_counter()-start
    raw=canonical(doc)
    with (HERE/"physical-search.json").open("xb") as f:f.write(raw)
    print(digest(raw),doc["elapsed_seconds"])
