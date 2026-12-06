"""Compile reference-side indices first, then write and audit unseen Federalist packets."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from cell_readback import SharedPhase
from phase_read import layout,pack
from two_block_lower import MODELS

ROOT=Path(__file__).resolve().parents[1]
LOCK="ae0afdb54eb1b69d9d6e45ea3ed22521cb5c7de3"
GUARD=1e-10


def verdict(loss, budget):
    return np.where(loss+GUARD<=budget,1,np.where(loss-GUARD>budget,2,0))


def compile_index(shared, low, budget):
    labels=verdict(shared.losses,budget)
    starts=np.flatnonzero(labels[1:]!=labels[:-1])+1
    index=bytearray([160+int(labels[0])])
    for state in starts:
        token=int(shared.tokens[shared.first[state-1]])
        index.extend(token.to_bytes(2,"little"))
        index.append(int(low[token]) + 16*int(labels[state]))
    mass=np.diff(np.r_[0.,shared.cuts,1.])
    most_likely=int(np.argmax(np.bincount(labels,weights=mass,minlength=3)))
    return bytes(index),most_likely


def run(cache,dest,model):
    dest.mkdir(exist_ok=True,parents=True)
    with np.load(cache/f"advice-{model}.npz",allow_pickle=False) as f:
        zs=f["scores"]
        keys=[(str(d),int(s)) for d,s in zip(f["article_id"],f["position"],strict=True)]
    if len(keys)!=96 or len(set(keys))!=96 or len(set(d for d,_ in keys))!=48:
        raise ValueError("Unexpected essay panel")
    prepared=[]
    for z,(doc,pos) in zip(zs,keys,strict=True):
        stamp=time.perf_counter()
        p,low,lo,hi,frac=layout(z)
        shared=SharedPhase(p,lo,hi,frac)
        setup_ms=1000*(time.perf_counter()-stamp)
        for name,budget in (("primary",.01),("tight",.002),("loose",.03),
                            ("midrange",float((shared.losses.min()+shared.losses.max())/2))):
            start=time.perf_counter()
            index,constant=compile_index(shared,low,budget)
            prepared.append(dict(essay=doc,position=pos,case=name,budget=budget,index=index.hex(),
                                 constant=constant,states=len(shared.losses),setup_ms=setup_ms,
                                 compile_ms=1000*(time.perf_counter()-start)))
    # All reference indices exist before the writer sees any random draw.
    (dest/f"{model}-indices.json").write_text(json.dumps(prepared,indent=2)+"\n","utf8")
    jobs=[]
    truth=[]
    path=cache/f"advice-packets-{model}.bin"
    digest=hashlib.sha256()
    with path.open("wb") as payload:
        for row,(z,(doc,pos)) in enumerate(zip(zs,keys,strict=True)):
            p,low,lo,hi,frac=layout(z)
            for rep in range(4):
                message=f"{LOCK}:{model}:{doc}:{pos}:{rep}:advice".encode("ascii")
                seed=int.from_bytes(hashlib.sha256(message).digest()[:16],"big")
                u=np.random.default_rng(seed).random()
                bits=u>=1-frac
                packet=pack(low+bits.astype(np.uint8))
                start=payload.tell()
                payload.write(packet)
                digest.update(packet)
                # The full decoder reads both nibbles, independently of the queried pivot.
                codes=np.frombuffer(packet,dtype=np.uint8)
                decoded=np.column_stack([codes&15,codes>>4]).ravel()[:len(p)]
                if not np.all((decoded==low)|(decoded==low+1)):
                    raise ArithmeticError("Invalid U4 packet")
                e=np.where(decoded==low,lo,hi)
                kl=float(np.log1p(np.dot(p,np.expm1(e)))-np.dot(p,e))
                sha=hashlib.sha256(packet).hexdigest()
                for item in prepared[4*row:4*row+4]:
                    sample=len(jobs)
                    jobs.append(dict(id=sample,start=start,vocabulary=len(p),index=item["index"]))
                    truth.append(dict(id=sample,model=model,essay=doc,position=pos,rep=rep,
                                      case=item["case"],budget=item["budget"],kl=kl,
                                      full_label=int(verdict(kl,item["budget"])),majority=item["constant"],
                                      index_bytes=len(item["index"])//2,payload_bytes=len(packet),
                                      scale_bytes=8*((len(p)+63)//64),sha256=sha))
    with tempfile.TemporaryDirectory() as tmp:
        j=Path(tmp)/"jobs.json"
        answers=Path(tmp)/"answers.json"
        j.write_text(json.dumps(jobs),"utf8")
        subprocess.run([sys.executable,"-I","-S",str(ROOT/"experiments/advice_reader.py"),
                        "--jobs",str(j),"--payload",str(path.resolve()),"--output",str(answers)],check=True)
        results=json.loads(answers.read_text("utf8"))
    for t,r in zip(truth,results,strict=True):
        if (t["id"]!=r["id"] or t["full_label"]!=r["verdict"] or
                len({g for g,_ in r["blocks"]})!=len(r["blocks"])):
            raise ArithmeticError("The isolated reader disagrees with full decode")
        t.update(verdict=r["verdict"],reads=len(r["blocks"]),read_bytes=sum(n for _,n in r["blocks"]),
                 groups=",".join(str(g) for g,_ in r["blocks"]))
    with (dest/f"{model}-records.csv").open("w",newline="",encoding="utf8") as out:
        w=csv.DictWriter(out,fieldnames=truth[0],lineterminator="\n")
        w.writeheader()
        w.writerows(truth)
    (dest/f"{model}-payload.json").write_text(json.dumps(dict(sha256=digest.hexdigest(),
        bytes=path.stat().st_size,lock=LOCK,packets=384),indent=2)+"\n","utf8")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--dest",type=Path,default=ROOT/"results/advice")
    ap.add_argument("--model",choices=MODELS,required=True)
    args=ap.parse_args()
    run(args.cache,args.dest,args.model)
