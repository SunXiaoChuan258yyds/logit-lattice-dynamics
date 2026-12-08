"""Score the registered mixed record without access to the dense teacher."""
import argparse
import itertools
import math
from pathlib import Path

import numpy as np
from mixed_record import decode, encode, feasible, point_weights, r
from qeval_bounds import prepare_pair
import compare as previous

PROTOCOL = "af7cf9da76faad30cf3b56a602ba085827177dbb"
MODES = ("offset","avx2")


def reduce_rows(rows):
    return {"scores":{a:r.mean([x["scores"][a] for x in rows]) for a in rows[0]["scores"]},
            "bounds":{m:{k:r.intervals([x["bounds"][m][k] for x in rows])
                         for k in rows[0]["bounds"][m]} for m in MODES}}


def ranked(aggregate, menus):
    return {key:{"point":min(menu,key=lambda a:(aggregate["scores"][a],a)),
                 "eligible":{m:previous.eligible(menu,aggregate["bounds"][m]) for m in MODES}}
            for key,menu in menus.items()}


def panel(source_packets, mixed_dir, docs, v, rows_sha, receipts, arrays, menus, by_document=False):
    """All arguments are publicly available to the writer or candidate-side evaluator."""
    pairs = sorted({tuple(sorted(p)) for menu in menus.values() for p in itertools.combinations(menu,2)})
    roster = {name:r.digest(path) for name,path in arrays.items()}
    mats = {a:np.load(path,mmap_mode="r",allow_pickle=False) for a,path in arrays.items()}
    n=sum(map(len,docs.values()))
    r.require(all(x.shape==(n,v) and x.dtype==np.float32 for x in mats.values()),"Candidate shape or dtype differs")
    frames, panelrows, children = {},[],{}
    for doc,idxs in docs.items():
        dest=mixed_dir/(doc+".mix8")
        receipt=encode(source_packets,dest,doc,len(idxs),v,rows_sha,receipts[doc])
        frames[doc]=receipt
        docrows=[]
        for idx,(scale,codes,ids,logs) in zip(idxs,decode(dest,doc,len(idxs),v,rows_sha,receipt),strict=True):
            mass=point_weights(scale,codes,ids,logs)
            r.require(abs(math.fsum(mass)-1)<1e-12 and np.all(mass>=0),"Invalid point predictor")
            boxes={m:feasible(scale,codes,ids,logs,m) for m in MODES}
            z={name:x[idx] for name,x in mats.items()}
            part={a:r.certified_softmax(x)[2] for a,x in z.items()}
            row={"scores":{a:-float(np.dot(mass,r.normalized(x.astype(float)))) for a,x in z.items()},
                 "bounds":{m:{} for m in MODES}}
            for a,b in pairs:
                contrast=prepare_pair(z[a],z[b],part[a],part[b])
                for m,box in boxes.items():
                    row["bounds"][m][a+"/"+b]=box.pair(contrast)
            docrows.append(row)
        panelrows.extend(docrows)
        if by_document:
            children[doc]=reduce_rows(docrows)
            children[doc]["decisions"]=ranked(children[doc],menus)
        print(doc,"ok",flush=True)
    agg=reduce_rows(panelrows)
    return {"protocol":PROTOCOL,"rows_sha256":rows_sha,"candidates":roster,"packets":frames,
            "bytes":sum(x["bytes"] for x in frames.values()),"panel":agg,
            "decisions":ranked(agg,menus),"documents":children}


def run(work,which,family,out,packet_store):
    study=previous.STUDY
    if which=="census":
        root,arrdir=work/family,work/"census"/family
        pred=r.read(study/"census/records"/(family+"-forecast.json"))
        packets=r.read(study/"records"/family/"packets.json")
    else:
        root=arrdir=work/"natural"/which/family
        pred=r.read(study/"natural/records"/which/(family+"-forecast.json"))
        packets=r.read(study/"natural/records"/which/(family+"-packets.json"))
    vocab,_,docs,rhash=r.identity(root,family)
    r.require(rhash==pred["rows_sha256"]==packets["rows_sha256"],"Rows mismatch")
    paths={a:arrdir/(a+".npy") for a in pred["candidate_sha256"]}
    result=panel(root/"packets",packet_store,docs,vocab,rhash,packets["docs"],paths,
                 previous.menu_inventory(which,pred),which!="census")
    r.require(result["candidates"]==pred["candidate_sha256"],"Candidate SHA mismatch")
    r.save(out,result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--panel",choices=("census","panel1","panel2"),required=True)
    p.add_argument("--family",choices=previous.FAMILIES,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--packets",type=Path,required=True)
    args=p.parse_args(); args.out.parent.mkdir(parents=True,exist_ok=True)
    run(args.work,args.panel,args.family,args.out,args.packets)
