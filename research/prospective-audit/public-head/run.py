"""The writer has teacher logits. The prediction reader receives the published packet and candidates only."""
import argparse
from hashlib import sha256
from fractions import Fraction
from itertools import combinations
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from codec import PublicMatrix, certified_softmax, contrast_interval, decode, encode, HEADER

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent
sys.path.insert(0, str(AUDIT/"publisher-transfer"))
from study import GAMMA, INPUTS, WORK, PUBS, read, save, sha

FAMILIES = ("smol135","smol360","qwen05","lfm350")
SETTINGS = (("lambada",0,48),("wiki",48,96))


def context(fam, start, stop, src):
    docs = src["dataset"]["documents"][start:stop]
    ids = [d["index"] for d in docs]
    if len(set(ids))!=stop-start:
        raise ValueError("Duplicate document identifier")
    binding = sha256(json.dumps([sha(INPUTS),fam,ids]).encode()).hexdigest()
    return ids,binding


def first_rows(fam, name, ids, cap, vocab):
    model = cap["models"][name]
    if model.get("alias_of") or name in cap["failures"]:
        raise ValueError("Missing or aliased capture "+name)
    rows=[]
    ordered=read(INPUTS)["dataset"]["documents"]
    ordinal={doc["index"]:k for k,doc in enumerate(ordered)}
    if len(ordinal)!=len(ordered):
        raise ValueError("Capture identifiers repeat across corpora")
    for i in ids:
        p=WORK/fam/"capture"/name/(str(i)+".npy")
        if sha(p)!=model["array_sha256"][ordinal[i]]:
            raise ValueError("Capture checksum differs")
        arr=np.load(p,mmap_mode="r",allow_pickle=False)
        if arr.dtype!=np.float32 or arr.ndim!=2 or arr.shape[0]<1 or arr.shape[1]!=vocab:
            raise ValueError("Unexpected capture dtype or dimensions")
        row=arr[0].copy()
        if not np.isfinite(row).all():
            raise ValueError("Nonfinite candidate or teacher row")
        rows.append(row)
    return np.stack(rows)


def writer(fam):
    start_time=time.perf_counter()
    src=read(INPUTS); cap=read(WORK/"capture.json");name=fam+"-teacher"
    file=WORK/"weights"/(name+".gguf")
    item=next(f for r in src["catalogs"] for f in r["files"] if f["id"]==name)
    if sha(file)!=item["sha256"]:raise ValueError("Different teacher file")
    matrix=PublicMatrix(file)
    meta=dict(matrix=matrix.info,full_gguf_sha256=item["sha256"],full_gguf_bytes=file.stat().st_size,
              capture_hashes=cap["models"][name]["array_sha256"],scopes={})
    for corpus,start,stop in SETTINGS:
        ids,binding=context(fam,start,stop,src)
        z=first_rows(fam,name,ids,cap,matrix.vocab)
        t=time.perf_counter(); data,rank,radii=encode(matrix,z,binding);secs=time.perf_counter()-t
        p=HERE/"packets"/(fam+"-"+corpus+".bin")
        p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
        p.with_suffix(".sha256").write_text(sha(p)+"\n",encoding="ascii")
        meta["scopes"][corpus]=dict(packet_sha256=sha(p),bytes=len(data),teacher_input_bytes=z.nbytes,
            binding=binding,writer_seconds=secs,rank=rank,per_row_radii=radii)
    meta["total_seconds_with_verification"]=time.perf_counter()-start_time
    save(HERE/"receipts"/(fam+"-writer.json"),meta)


def reader(fam):
    src=read(INPUTS);cap=read(WORK/"capture.json");pre=read(AUDIT/"publisher-transfer/preflight.json")
    matrix=PublicMatrix(WORK/"weights"/(fam+"-teacher.gguf"))
    names=[fam+"-"+p for p in PUBS]
    if pre["families"][fam]["errors"]:raise ValueError("Candidate preflight failed")
    results={}
    for corpus,start,stop in SETTINGS:
        t=time.perf_counter()
        ids,binding=context(fam,start,stop,src)
        p=HERE/"packets"/(fam+"-"+corpus+".bin")
        data=p.read_bytes()
        if sha256(data).hexdigest()!=p.with_suffix(".sha256").read_text("ascii").strip():
            raise ValueError("Published packet digest mismatch")
        center,r=decode(matrix,data,binding,len(ids))
        a={n:first_rows(fam,n,ids,cap,matrix.vocab) for n in names}
        pairs=list(combinations(names,2)); intervals={p:[] for p in pairs}; pts={n:[] for n in names}
        for i,row in enumerate(center):
            sm=certified_softmax(row)
            lz={n:certified_softmax(a[n][i])[2] for n in names}
            for n in names:
                pts[n].append(.5*sum(lz[n])-float(np.dot(sm[0],a[n][i].astype(float))))
            for x,y in pairs:
                intervals[x,y].append(contrast_interval(sm,r[i],a[x][i],a[y][i],lz[x],lz[y]))
        bounds={};upper={n:0. for n in names}
        for (x,y),rows in intervals.items():
            lo=math.nextafter(math.nextafter(math.fsum(a for a,b in rows),-math.inf)/len(ids),-math.inf)
            hi=math.nextafter(math.nextafter(math.fsum(b for a,b in rows),math.inf)/len(ids),math.inf)
            bounds[x+"/"+y]=[lo,hi];upper[x]=max(upper[x],hi);upper[y]=max(upper[y],-lo)
        scores={n:math.fsum(l)/len(ids) for n,l in pts.items()}
        center_choice=min(names,key=lambda n:(scores[n],n))
        good=[n for n in names if Fraction.from_float(upper[n])<=Fraction(1,10000)]
        pick=center_choice if center_choice in good else min(good,key=lambda n:(upper[n],n),default=None)
        results[corpus]=dict(packet_sha256=sha(p),bytes=len(data),row_bytes=2*matrix.width+4,header_bytes=HEADER.size,
            dense16_row_bytes=2*matrix.vocab+8,
            break_even_rows=math.ceil((matrix.info["bytes"]+HEADER.size)/(2*matrix.vocab+8-(2*matrix.width+4))),
            candidate_initial_row_bytes=sum(x.nbytes for x in a.values()),
            centers=scores,center_pick=center_choice,pick=pick,regret_upper=upper,bounds=bounds,
            max_reader_radius=float(r.max()),median_reader_radius=float(np.median(r)),min_reader_radius=float(r.min()),
            reader_seconds=time.perf_counter()-t)
    save(HERE/"receipts"/(fam+"-predictions.json"),dict(family=fam,gamma=GAMMA,
         manifest=sha(INPUTS),codec=sha(HERE/"codec.py"),reader=sha(Path(__file__)),scopes=results))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("role",choices=("write","predict"))
    parser.add_argument("family",choices=FAMILIES)
    args=parser.parse_args()
    (writer if args.role=="write" else reader)(args.family)
