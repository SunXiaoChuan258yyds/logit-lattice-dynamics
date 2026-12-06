"""Write randomized 4-bit caches; audit by actual block reads under two distinct contracts."""
import argparse
import hashlib
import io
import math
from pathlib import Path
import time

import numpy as np

from cell_readback import CellProblem, SharedPhase
from joint_panel import write_csv

ROOT=Path(__file__).resolve().parents[1]
LOCK="1957236ba4feed99ea62dbb3360fe51c4b5ae565"
BUDGETS=(.01,.002,.03)


def layout(z):
    z=z.astype(float)
    p=np.exp(z-z.max());p/=p.sum()
    center=float(np.float32(p@z))
    exact=z-center
    y=exact.astype(np.float32).astype(float)
    padded=np.pad(y,(0,(-len(y))%64),mode="edge").reshape(-1,64)
    mins=padded.min(axis=1)
    scale=(padded.max(axis=1)-mins)/15
    rounded=scale.astype(np.float32)
    step=np.where(rounded.astype(float)<scale,np.nextafter(rounded,np.float32(np.inf)),rounded).astype(float)
    mins=np.repeat(mins,64)[:len(z)]
    step=np.repeat(step,64)[:len(z)]
    raw=np.clip((y-mins)/np.where(step==0,1.,step),0.,15.)
    codes=np.floor(raw).astype(np.uint8)
    r=raw-codes
    lo=mins+step*codes-exact
    hi=lo+np.where(r>0,step,0.)
    return p,codes,lo,hi,r


def generator(model,doc,pos,rep,writer):
    key=f"{LOCK}:{model}:{doc}:{pos}:{rep}:{writer}"
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:16],"big"))


def pack(codes):
    codes=np.pad(codes,(0,len(codes)%2))
    return (codes[::2] | (codes[1::2]<<4)).tobytes()


class Reader:
    def __init__(self, stream, start, lowcodes):
        self.stream=stream
        self.start=start
        self.lowcodes=lowcodes
        self.bytes=0
        self.groups=[]

    def bits(self,index):
        first=64*index
        low=self.lowcodes[first:first+64]
        self.stream.seek(self.start+first//2)
        chunk=self.stream.read((len(low)+1)//2)
        pairs=np.frombuffer(chunk,np.uint8)
        codes=np.column_stack((pairs&15,pairs>>4)).ravel()[:len(low)]
        if np.any((codes!=low)&(codes!=low+1)): raise ValueError("Illegal code")
        self.bytes+=len(chunk)
        self.groups.append(index)
        return codes>low


def endpoint_trace(cell, reader, order, budget):
    groups=len(order)
    points=sorted({0,1,2,4,8,16,32,64,groups//4})
    known=np.zeros(len(cell.p),dtype=bool)
    error=cell.lo.copy()
    last=0
    at_two="unresolved"
    for point in points:
        for index in order[last:point]:
            i=int(index)*64
            sl=slice(i,i+64)
            bits=reader.bits(int(index))
            known[sl]=True
            error[sl]=np.where(bits,cell.hi[sl],cell.lo[sl])
        lo,vertex,hi=cell.complete(known,error)
        verdict="accept" if hi+1e-10<=budget else "reject" if lo-1e-10>budget else "unresolved"
        if point<=2: at_two=verdict
        if verdict!="unresolved":
            return point, verdict,lo,hi,at_two,vertex
        last=point
    return last,verdict,lo,hi,at_two,vertex


def run(cache,dest,model):
    data=np.load(cache/f"joint-{model}.npz",allow_pickle=False)
    out=cache/f"phase-{model}.bin"
    keys=[]
    with out.open("wb") as f:
        for i,(raw,doc,pos) in enumerate(zip(data["scores"],data["article_id"],data["position"],strict=True)):
            _,codes,_,_,r=layout(raw)
            for rep in range(4):
                for writer in ("shared","independent"):
                    gen=generator(model,doc,pos,rep,writer)
                    u=gen.random() if writer=="shared" else gen.random(len(r))
                    body=pack(codes+(u>=1-r).astype(np.uint8))
                    keys.append((i,str(doc),int(pos),rep,writer,f.tell(),len(body),hashlib.sha256(body).hexdigest()))
                    f.write(body)
    rows=[]
    prev=None
    with out.open("rb",buffering=0) as stream, out.open("rb",buffering=0) as scorer:
        for i,doc,pos,rep,writer,offset,length,digest in keys:
            if i!=prev:
                p,codes,lo,hi,r=layout(data["scores"][i]);prev=i
                cell=CellProblem(p,lo,hi)
                shared=SharedPhase(p,lo,hi,r)
                mass=np.pad(p,(0,(-len(p))%64)).reshape(-1,64).sum(axis=1)
                order=np.argsort(-mass,kind="stable")
            scorer.seek(offset); body=scorer.read(length)
            if hashlib.sha256(body).hexdigest()!=digest: raise ValueError("Wrong payload")
            pairs=np.frombuffer(body,np.uint8)
            bits=np.column_stack((pairs&15,pairs>>4)).ravel()[:len(r)]>codes
            e=np.where(bits,hi,lo)
            kl=float(np.log1p(p@np.expm1(e))-p@e)
            # Verification-only replay has access to the generator state.
            rng=generator(model,doc,pos,rep,writer)
            replay=rng.random() if writer=="shared" else rng.random(len(r))
            if not np.array_equal(bits,replay>=1-r): raise ValueError("Seed replay mismatch")
            for g in BUDGETS:
                methods=["cell"] if writer=="independent" else ["cell","phase"]
                for method in methods:
                    rd=Reader(stream,offset,codes)
                    start=time.perf_counter()
                    if method=="phase":
                        n,status,lb,ub=shared.audit(g,rd.bits)
                        at_two=status if n<=2 else "unresolved"
                        witness=ub
                    else:
                        n,status,lb,ub,at_two,witness=endpoint_trace(cell,rd,order,g)
                    elapsed=time.perf_counter()-start
                    if len(set(rd.groups))!=n or len(rd.groups)!=n:
                        raise ValueError("Read accounting mismatch")
                    if not lb-1e-10 <= kl <= ub+1e-10:
                        raise ValueError("Uncovered realization")
                    if (status=="accept" and kl>g+1e-10) or (status=="reject" and kl<g-1e-10):
                        raise ValueError("Wrong decision")
                    rows.append(dict(model=model,article=doc,position=pos,rep=rep,writer=writer,method=method,
                        budget=g,groups=len(order),read=n,bytes_read=rd.bytes,payload=length,metadata=8*len(order),
                        lower=lb,upper=ub,witness=witness,status=status,at_two=at_two,realized_kl=kl,
                        mean_shared=shared.average,phase_states=len(shared.cuts)+1,
                        time_ms=elapsed*1000.,sha256=digest))
    dest.mkdir(exist_ok=True,parents=True)
    write_csv(dest/f"{model}.csv.gz",rows)
    print(model,len(keys),len(rows),out.stat().st_size,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--model",required=True)
    ap.add_argument("--dest",type=Path,default=ROOT/"results/phase-read")
    args=ap.parse_args()
    run(args.cache,args.dest,args.model)
