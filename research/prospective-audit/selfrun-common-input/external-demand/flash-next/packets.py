"""Evaluate physical paid teacher packets on the original odd valid vocabulary."""
import argparse
from collections import Counter
import hashlib
import math
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
from acquire import DIG, HERE, RAW, gitlock, matrix, read, save

STUDY=HERE.parents[1]
sys.path.insert(0,str(STUDY/"reversible-bitmap"))
from codec import BLOCK, HEADER, TAG, encode, np, pure_row, ref, shape, unpack_envelope
from reversible_bounds import Supplemental, physical, prepare_pair

V=248077
GAMMA=0.0001
METHODS=("pure","norm","head","group_only","groups")


def wire(case,kind):
    return RAW/"packets"/(case+"."+kind)


def save_bytes(path,b):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert path.read_bytes()==b
    else:path.write_bytes(b)


def pure_packet(z,case,frame_sha,runtime):
    torch,api=runtime
    nb,k,stride=shape(V)
    buf=bytearray(ref.document_header(b"BMPS",len(z),V,frame_sha,case))
    missing=[]
    for logits in z:
        head=api["topk_of"](torch.from_numpy(logits.copy()).log_softmax(-1),k)
        ids=head.ids.numpy()
        mask=np.zeros(V,dtype=np.uint8);mask[ids]=1
        packed=np.packbits(mask,bitorder="little")
        assert len(packed)==nb and np.unpackbits(packed,bitorder="little")[V:].sum()==0
        logs=head.logprobs.numpy().astype("<f4")
        row=head.tail.numpy().astype("<f4").tobytes()+packed.tobytes()+logs[np.argsort(ids)].tobytes()
        assert len(row)==stride and len(pure_row(row,V)[0])==k
        buf.extend(row)
        p,_,_=ref.certified_softmax(logits)
        missing.append(float(np.sum(p[mask==0],dtype=np.float64)))
    return bytes(buf),missing


def predict():
    runtime=ref.qeval(ref.QEV)
    assert runtime[0].get_num_threads()==1
    frame=read(HERE/"frame.json")
    fhash=DIG((HERE/"frame.json").read_bytes())
    result={}
    for case,item in frame["docs"].items():
        z=matrix("teacher",case)
        pure,tail=pure_packet(z,case,fhash,runtime)
        met={}
        for kind in ("pure",*TAG):
            b=pure if kind=="pure" else encode(pure,z,kind)
            save_bytes(wire(case,kind),b)
            recovered,sides=unpack_envelope(wire(case,kind).read_bytes())
            assert len(b)==len(pure) and recovered==pure
            met[kind]=dict(bytes=len(b),sha256=DIG(b),reversible_added=bool(sides))
        result[case]=dict(positions=item["positions"],tail_mass=tail,mean_tail_mass=math.fsum(tail)/4,
                          predicts_pure_suffices=math.fsum(tail)/4<=GAMMA,packets=met)
    nb,k,stride=shape(V)
    return dict(docs=result,pooled_predicts_pure_suffices=math.fsum(x["mean_tail_mass"] for x in result.values())/10<=GAMMA,
        qeval_sha256=ref.digest(ref.QEV),torch=runtime[0].__version__,cpu_dispatch=runtime[0].backends.cpu.get_cpu_capability(),
        frame_sha256=fhash,teacher_receipt_sha256=DIG((HERE/"teacher-rows.json").read_bytes()),header_bytes=HEADER.size,
        stride=stride,k=k,mask_bytes=nb,unused_mask_bits=8*nb-V,registered_nominal_row_budget=V+8,
        numerical_contract="offset-only; legacy AVX2 denominator bound is registered only for V=49152,65536,151936")


def actions(bound):
    lo,hi=bound
    regrets={"A":max(0.,hi),"B":max(0.,-lo)}
    eligible=[a for a,r in regrets.items() if r<=GAMMA]
    return dict(bound=list(bound),upper_regret=regrets,eligible=eligible,
                selected=min(eligible,key=lambda a:(regrets[a],a)) if eligible else None)


def blind(lock):
    for name in ("predictions.json","A-rows.json","B-rows.json"):gitlock(name,lock)
    preds=read(HERE/"predictions.json")
    out={};allrows={kind:[] for kind in METHODS}
    for case,item in preds["docs"].items():
        a,b=matrix("A",case),matrix("B",case)
        pure=wire(case,"pure").read_bytes()
        sides={}
        for name in TAG:
            data=wire(case,name).read_bytes();assert DIG(data)==item["packets"][name]["sha256"]
            orig,p=unpack_envelope(data);assert orig==pure
            sides[name]=p
        assert DIG(pure)==item["packets"]["pure"]["sha256"]
        n=4;stride=shape(V)[2]; rows=[];docbounds={kind:[] for kind in METHODS}
        for j in range(n):
            raw=pure[HEADER.size+j*stride:HEADER.size+(j+1)*stride]
            ids,lp,tail,_=pure_row(raw,V); c=prepare_pair(a[j],b[j])
            base=physical(ids,lp,tail,V,"offset").pair(c)
            details={};rowbounds={}
            for name in METHODS:
                actual="groups" if name=="group_only" else name
                bound=base
                if name!="pure" and sides[actual]:
                    side=sides[actual][j]
                    if name=="group_only":
                        tag,fields,compressed=side
                        side=(tag,fields[:18+8*((V+BLOCK-1)//BLOCK)],compressed)
                    box=Supplemental(raw,side,V)
                    v=box.pair(c);bound=[max(base[0],v[0]),min(base[1],v[1])]
                    details[name]=box.info
                assert bound[0]<=bound[1]
                rowbounds[name]=list(bound);docbounds[name].append(bound);allrows[name].append(bound)
            rows.append(dict(position=item["positions"][j],bounds=rowbounds,paid_fields=details))
        out[case]=dict(rows=rows,decisions={k:actions(ref.intervals(bs)) for k,bs in docbounds.items()})
    return dict(docs=out,pooled={k:actions(ref.intervals(v)) for k,v in allrows.items()},lock=lock)


def guard(event,args):
    if event=="open" and isinstance(args[0],(str,bytes,os.PathLike)):
        p=Path(os.fsdecode(args[0]))
        if p.parent.name=="teacher" or p.name in ("reveal.json","kl-wiki2-xe.json","kl-wiki2-td.json"):
            raise PermissionError("Blind reader cannot open dense teacher or oracle: "+str(p))


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("stage",choices=["predict","blind"]);cli.add_argument("--lock")
    args=cli.parse_args()
    if args.stage=="predict":save(HERE/"predictions.json",predict())
    else:
        sys.addaudithook(guard)
        save(HERE/"decisions.json",blind(args.lock))
