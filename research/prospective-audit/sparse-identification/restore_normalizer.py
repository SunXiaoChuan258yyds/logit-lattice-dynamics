"""Search byte-identical sparse teacher rows and recompute each retained teacher's losses from its physical FP32 input."""
import argparse
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np
from collisions import HERE, STUDY, bounded_score, certified_softmax, qeval, read, sha
from normalizer_replay import game

def capture_rows(work,late):
    if not late:
        registry=read(STUDY/"publisher-transfer/raw-index.json")["files"]
        def get(rel):
            blob=(work/rel).read_bytes(); assert sha(blob)==registry[rel]["sha256"];return blob
        for fam,corpus in itertools.product(("smol135","smol360","qwen05","lfm350"),("lambada","wiki")):
            base=f"{fam}/packets/{corpus}"
            meta=json.loads(get(base+"/meta.json"));packet=get(base+"/qeval.bin");names=meta["names"]
            def row_gen():
                for j,row in enumerate(meta["rows"]):
                    def array(name):
                        return np.load(io.BytesIO(get(f"{fam}/capture/{name}/{row['id']}.npy")),allow_pickle=False)[0].copy()
                    yield row["id"],packet[1540*j:1540*(j+1)],array(fam+"-teacher"),[array(n) for n in names]
            yield fam+"/"+corpus,names,row_gen()
    else:
        ev=STUDY/"chronological-release"
        assert (ev/"predictions.json").is_file() and (ev/"results.json").is_file(), "Run after the late-file dense reveal"
        prod=read(work/"producer.json")
        for fam,labels in [("qwen",("vultr","ax","bug","oldcard")),("gpt2",("qf","mr","mr-static","bat","al"))]:
            names=[fam+"-"+v for v in labels];stem=work/"packets"/fam/"all"
            meta=read(stem/"meta.json");packet=(stem/"qeval.bin").read_bytes();pr=prod["families"][fam]
            assert sha(packet)==read(stem/"manifest.json")["qeval_sha256"] and len(packet)==1540*len(meta["rows"])
            tp=work/"escrow"/(fam+".npy");assert sha(tp.read_bytes())==pr["escrow_sha256"]
            archive=np.load(tp,allow_pickle=False,mmap_mode="r")
            def row_gen():
                active=None
                for j,r in enumerate(meta["rows"]):
                    case,index=r["id"].rsplit("/",1)
                    if active!=case:
                        active=case; arr=[];row=0
                        for n in names:
                            src=work/"capture"/n/(case+".npy");record=read(src.with_suffix(".receipt.json"))
                            assert sha(src.read_bytes())==record["sha256"]
                            arr.append(np.load(src,allow_pickle=False,mmap_mode="r"))
                    yield r["id"],packet[1540*j:1540*(j+1)],archive[j].copy(),[x[row].copy() for x in arr]
                    row+=1
            yield fam+"/all",names,row_gen()

def construct(z,candidates,orig,torch,api):
    def encode(array):
        lp=torch.from_numpy(array).log_softmax(-1)
        item=api["topk_of"](lp,128)
        record=(item.ids.numpy().astype("<i8").tobytes()+item.logprobs.numpy().astype("<f4").tobytes()+item.tail.numpy().astype("<f4").tobytes())
        return record,float(lp[anchor])
    ids=np.frombuffer(orig,dtype="<i8",count=128);anchor=int(ids[0])
    observed,want=encode(z);assert observed==orig and np.isfinite(z).all()
    c=[v.astype(float) for v in candidates]; parts=[certified_softmax(v)[2] for v in c]
    base_p,e,_=certified_softmax(z)
    tail=np.flatnonzero(z.astype(float)<float(z[ids].min())-.001)
    src=tail[np.argsort(z[tail],kind="stable")];values=z[src].astype(float)
    worlds=[]
    for a,b in itertools.permutations(range(len(c)),2):
        diff=c[b]-c[a]
        dst=tail[np.argsort(diff[tail],kind="stable")]
        alt=z.copy(); best=float(np.sum(base_p*diff));chosen=None
        final_p=base_p;err=e;digest=sha(z.tobytes())
        def at(shift):
            alt[dst]=(values+shift).astype("<f4")
            return encode(alt)
        # A monotonicity failure can only lose a candidate; every accepted output is independently tested byte for byte.
        left,right=-.00025,.00025; shift=0.
        for step in range(42):
            record,pivot=at(shift)
            if record==orig:
                p,e1,_=certified_softmax(alt)
                if float(np.sum(p*diff))>best:
                    chosen=shift;final_p=p;err=e1;digest=sha(alt.tobytes())
                break
            if pivot>want:left=shift
            elif pivot<want:right=shift
            else:
                # A given pivot may round equally for different underlying log partitions. Use the remaining retained values.
                old=np.frombuffer(orig,dtype="<f4",count=128,offset=1024)
                new=np.frombuffer(record,dtype="<f4",count=128,offset=1024)
                if new.sum(dtype=float)>old.sum(dtype=float):left=shift
                else:right=shift
            mid=(left+right)/2
            if mid==shift:break
            shift=mid
        worlds.append(dict(pair=[a,b],shift=chosen,row_sha256=digest,
                           costs=[bounded_score(v,final_p,err,part) for v,part in zip(c,parts)]))
    return worlds

def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--qeval-source",type=Path,required=True);cli.add_argument("--out",type=Path,required=True);cli.add_argument("--late",action="store_true")
    args=cli.parse_args();torch,api=qeval(args.qeval_source);cases={};summary={}
    for key,names,gen in capture_rows(args.work,args.late):
        rows=[]
        for idx,packet,z,c in gen:
            assert all(x.shape==z.shape and x.dtype.str=="<f4" for x in c)
            rows.append(dict(id=idx,packet_sha256=sha(packet),worlds=construct(z,c,packet,torch,api)))
        case=dict(names=names,rows=rows);cases[key]=case;summary[key]=game(case)
        print(key,summary[key],flush=True)
    data=(json.dumps(dict(qeval_sha256=sha(args.qeval_source.read_bytes()),torch=torch.__version__,cases=cases,summary=summary),allow_nan=False,separators=(",",":"))+"\n").encode()
    if args.out.exists() and args.out.read_bytes()!=data:raise ValueError("A different result already exists")
    args.out.write_bytes(data)
if __name__=="__main__":main()
