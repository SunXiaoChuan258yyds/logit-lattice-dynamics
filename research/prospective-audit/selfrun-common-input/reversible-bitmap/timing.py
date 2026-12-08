"""Timed three-file resident-candidate decisions, including original scoring and optional refinement."""
import argparse
import hashlib
import json
import os
import time

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

from codec import HEADER, TAG, np, pure_row, ref, shape, unpack_envelope
from evaluate import find_action
from frames import RAW, read, scopes, source
from reversible_bounds import Supplemental, physical, prepare_pair


def once(key, mode, label, menu, kind, mats, parts, indices, mapping):
    start=time.perf_counter()
    locations={}
    read_s=0.
    for i in indices:
        doc,j,oldpath=mapping[i]
        if doc in locations:
            continue
        tick=time.perf_counter()
        wire=(oldpath if kind=="pure" else RAW/key/(doc+"."+kind)).read_bytes()
        original,sides=unpack_envelope(wire)
        _,n,v,_=HEADER.unpack_from(original)
        stride=shape(v)[2]
        rows=[original[HEADER.size+r*stride:HEADER.size+(r+1)*stride] for r in range(n)]
        locations[doc]=(rows,sides,v)
        read_s+=time.perf_counter()-tick
    tick=time.perf_counter()
    pairs=[tuple(sorted((a,b))) for j,a in enumerate(menu) for b in menu[j+1:]]
    comparisons={}
    bounds={}
    for i in indices:
        doc,j,_=mapping[i]
        rows,sides,v=locations[doc]
        ids,logs,tail,_=pure_row(rows[j],v)
        box=physical(ids,logs,tail,v,mode)
        for a,b in pairs:
            c=prepare_pair(mats[a][i],mats[b][i],parts[i,a],parts[i,b])
            comparisons[i,a,b]=c
            bounds.setdefault(a+"/"+b,[]).append(box.pair(c))
    bounds={k:ref.intervals(v) for k,v in bounds.items()}
    chosen,_=find_action(menu,bounds)
    pure_s=time.perf_counter()-tick
    refine_s=0.
    if chosen is None and kind != "pure":
        tick=time.perf_counter()
        extra={}
        for i in indices:
            doc,j,_=mapping[i]
            rows,sides,v=locations[doc]
            if not sides:
                return dict(action=None,decode_s=read_s,pure_score_s=pure_s,
                            refine_s=time.perf_counter()-tick,total_s=time.perf_counter()-start)
            box=Supplemental(rows[j],sides[j],v)
            for a,b in pairs:
                extra.setdefault(a+"/"+b,[]).append(box.pair(comparisons[i,a,b]))
        for k,values in extra.items():
            lo,hi=ref.intervals(values)
            bounds[k]=[max(lo,bounds[k][0]),min(hi,bounds[k][1])]
        chosen,_=find_action(menu,bounds)
        refine_s=time.perf_counter()-tick
    return dict(action=chosen,decode_s=read_s,pure_score_s=pure_s,
                refine_s=refine_s,total_s=time.perf_counter()-start)


def run():
    out={}
    for key,label,mode,requested in [("lfm350","rfc","avx2","ddd/dgu/dug"),
                                     ("gemma270","early","offset","IQ4_NL/IQ4_XS/Q3_K_M")]:
        folder,hashes,groups=scopes(key)
        _,idx,menus,_,_,_=next(g for g in groups if g[0]==label)
        menu=menus[requested]
        _,packets,_,_=source(key)
        marks=read(RAW/key/"writer.json")["documents"]
        mapping={v["start"]+j:(doc,j,packets/(doc+".pure")) for doc,v in marks.items() for j in range(v["n"])}
        elapsed=time.perf_counter()
        mats={a:np.load(folder/(a+".npy"),mmap_mode="r") for a in menu}
        parts={(i,a):ref.certified_softmax(mats[a][i])[2] for i in idx for a in menu}
        part_s=time.perf_counter()-elapsed
        records={kind:[] for kind in ("pure",*TAG)}
        formats=list(records)
        for rep in range(3):
            for kind in formats[rep:]+formats[:rep]:
                records[kind].append(once(key,mode,label,menu,kind,mats,parts,idx,mapping))
        out[key]=dict(panel=label,menu=requested,parts_s=part_s,repeats=records)
        print(key,[(k,round(np.median([x["total_s"] for x in v]),3)) for k,v in records.items()],flush=True)
    (RAW/"benchmark.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
