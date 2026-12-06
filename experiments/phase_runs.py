"""Retrospective decision-run readback on the existing shared-phase payloads."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from cell_readback import SharedPhase
from phase_read import BUDGETS, ROOT, Reader, layout


def compare_model(model, cache, records):
    with gzip.open(records/f"{model}.csv.gz","rt",encoding="utf8",newline="") as file:
        original = {(r["article"],int(r["position"]),int(r["rep"]),float(r["budget"])):r
                    for r in csv.DictReader(file) if r["method"]=="phase" and r["writer"]=="shared"}
    table = {g:dict(model=model,budget=g,decisions=0,original_reads=0,run_reads=0,
                    fewer=0,same=0,more=0,max_runs=0,max_original=0,max_new=0)
             for g in BUDGETS}
    with np.load(cache/f"joint-{model}.npz",allow_pickle=False) as data, \
            (cache/f"phase-{model}.bin").open("rb",buffering=0) as stream:
        for row,(z,article,pos) in enumerate(zip(data["scores"],data["article_id"],
                                                  data["position"],strict=True)):
            p,low_codes,lo,hi,r=layout(z)
            phase=SharedPhase(p,lo,hi,r)
            length=(len(p)+1)//2
            runs={}
            for g in BUDGETS:
                signs=np.where(phase.losses+1e-10<=g,1,np.where(phase.losses-1e-10>g,-1,0))
                runs[g]=1+int(np.count_nonzero(signs[1:]!=signs[:-1]))
            for rep in range(4):
                offset=(8*row+2*rep)*length
                stream.seek(offset)
                hash_value=hashlib.sha256(stream.read(length)).hexdigest()
                for g in BUDGETS:
                    ref=original.pop((str(article),int(pos),rep,g))
                    if ref["sha256"]!=hash_value:
                        raise ValueError("Shared-phase payload hash differs from the original audit.")
                    audit=Reader(stream,offset,low_codes)
                    count,status,left,right=phase.audit(g,audit.bits,by_runs=True)
                    actual=float(ref["realized_kl"])
                    if (status!=ref["status"] or not left-1e-10<=actual<=right+1e-10
                            or count!=len(set(audit.groups)) or count!=len(audit.groups)
                            or count>(runs[g]-1).bit_length()):
                        raise ValueError("Invalid phase verdict, read count, or interval.")
                    out=table[g]
                    old=int(ref["read"])
                    out["decisions"]+=1
                    out["original_reads"]+=old
                    out["run_reads"]+=count
                    out["fewer" if count<old else "more" if count>old else "same"]+=1
                    out["max_runs"]=max(out["max_runs"],runs[g])
                    out["max_original"]=max(out["max_original"],old)
                    out["max_new"]=max(out["max_new"],count)
    if original:
        raise ValueError("The original audit contains additional shared-phase decisions.")
    return list(table.values())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--records",type=Path,default=ROOT/"results/phase-read")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    result=[]
    for model in ("distilgpt2","opt-125m","pythia-1b"):
        rows=compare_model(model,args.cache,args.records)
        result.extend(rows)
        print(model,sum(row["decisions"] for row in rows),flush=True)
    output=json.dumps(result,indent=2)+"\n"
    if args.output:
        args.output.write_text(output,encoding="utf8")
    else:
        print(output,end="")
