"""Fetch registered ranges in two stages; encode and test each two-position chunk."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import struct
import subprocess
import sys
from time import perf_counter

import numpy as np

from sources import HERE, RAW, SALT, read, save, sha
sys.path.insert(0,str(HERE.parent/"cross-evaluator"))
sys.path.insert(0,str(HERE.parent/"native-sufficiency"))
from acquire import part
from codec import frame, pack, retained, unpack
from native_oracle import NAMES, compiled_oracle, subset


def choose(repo_hash, tag, values, n):
    return sorted(values,key=lambda i:(sha(f"{SALT}/{repo_hash}/{tag}/{i}".encode()),i))[:n]


def fetch(obj, name, offset, length, proxy):
    out=RAW/obj["sha256"]/name
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        data=out.read_bytes()
    else:
        data=part(obj,offset,offset+length-1,proxy)
        out.write_bytes(data)
    if len(data)!=length:
        raise ValueError(f"Invalid cached range {out}")
    return data,dict(first=offset,last=offset+length-1,sha256=sha(data),bytes=len(data))


def header(obj, proxy):
    raw,receipt=fetch(obj,"header.bin",0,20,proxy)
    magic,ctx,v,n=struct.unpack("<8siii",raw)
    if magic!=b"_logits_" or ctx<6 or v<1 or n<8:
        raise ValueError(str((magic,ctx,v,n)))
    count=ctx-1-ctx//2
    width=8+2*(v+v%2)
    start=20+4*n*ctx
    if start+n*count*width!=obj["size"]:
        raise ValueError(f"Expected {start+n*count*width} bytes, observed {obj['size']}")
    ids=choose(obj["sha256"],"chunk",range(n),8)
    sample=[dict(chunk=c,positions=sorted(choose(obj["sha256"],f"row/{c}",range(ctx//2,ctx-1),2))) for c in ids]
    return dict(obj=obj,header=receipt,context=ctx,vocabulary=v,chunks=n,
                start=start,positions_per_chunk=count,width=width,sample=sample)


def data_receipts(h, groups, proxy):
    obj=h["obj"]; ctx=h["context"]; width=h["width"];count=h["positions_per_chunk"]
    def get(g):
        c=g["chunk"]
        tokens,tokreceipt=fetch(obj,f"tokens-{c}.bin",20+4*c*ctx,4*ctx,proxy)
        rows=[]
        for j in g["positions"]:
            start=h["start"]+(c*count+j-ctx//2)*width
            row,receipt=fetch(obj,f"row-{c}-{j}.bin",start,width,proxy)
            target=struct.unpack_from("<i",tokens,4*(j+1))[0]
            rows.append((j,target,row,receipt))
        return c,tokreceipt,rows
    with ThreadPoolExecutor(3) as ex:
        return list(ex.map(get,groups))


def make_panel(blobs):
    prefix=struct.pack("<4sII",b"NHP7",1,len(blobs))
    cursor=12+16*len(blobs); directory=bytearray()
    for chunk,blob in blobs:
        directory.extend(struct.pack("<IIQ",chunk,len(blob),cursor))
        cursor+=len(blob)
    panel=prefix+directory+b"".join(b for _,b in blobs)
    assert len(panel)==cursor
    for i,(c,b) in enumerate(blobs):
        dc,sz,off=struct.unpack_from("<IIQ",panel,12+16*i)
        assert dc==c and panel[off:off+sz]==b
    return bytes(panel)


def native_check(oracle,obj_hash,c,j,raw,full,sparse,v,target):
    _,lp,ids=subset(raw,v)
    seed=int(sha(f"{SALT}/{obj_hash}/probe/{c}/{j}".encode())[:16],16)
    tops=int(np.argmax(lp)); digest=[]
    for z in (np.zeros(v,"<f4"),np.random.Generator(np.random.PCG64(seed)).standard_normal(v).astype("<f4")):
        results=[oracle.score(z,x,target) for x in (raw,full,sparse)]
        results.append(oracle.sparse_score(z,ids,lp[ids],target,float(lp[target]),tops))
        bits=[struct.pack("<"+"d"*len(NAMES),*(r[k] for k in NAMES)) for r in results]
        if not (bits[0]==bits[1]==bits[2]==bits[3]):
            raise AssertionError(f"Score discrepancy ({c},{j}): {results}")
        digest.append(sha(bits[0]))
    return digest


def stats(F,E,A,active):
    change=F-E
    return dict(active_fraction=active, full=F,effective=E,raw=A,
                net={str(r):r*change-A-E for r in (1,4,16)},
                symmetric_net={str(r):(r+1)*change for r in (1,4,16)},
                positive_from=(A+E)//change+1 if change>0 else None)


def panel(h, groups, proxy, oracle, stage):
    v=h["vocabulary"];o=h["obj"];groups_out=[]; packets={mode:[] for mode in ("full","effective","raw")}; active=0
    times=dict(full=0.,canonicalize=0.,effective=0.,frame=0.)
    for c,token_receipt,rows in data_receipts(h,groups,proxy):
        head=frame(c,[j for j,_,_,_ in rows],[t for _,t,_,_ in rows],o["sha256"],v)
        blobs={mode:bytearray(head) for mode in packets};rowrecords=[]
        for j,t,raw,rec in rows:
            start=perf_counter();can,n=retained(raw,t,v);times["canonicalize"]+=perf_counter()-start
            start=perf_counter();fp=pack(raw);times["full"]+=perf_counter()-start
            start=perf_counter();ep=pack(can);times["effective"]+=perf_counter()-start
            restored,restored_eff=unpack(fp,v),unpack(ep,v)
            assert restored==raw and restored_eff==can
            digests=native_check(oracle,o["sha256"],c,j,raw,restored,restored_eff,v,t)
            for mode,data in [("full",fp),("effective",ep),("raw",raw)]: blobs[mode].extend(data)
            rowrecords.append(dict(position=j,target=t,source=rec,active=n,score_sha256=digests))
            active+=n
        for mode,b in blobs.items(): packets[mode].append((c,bytes(b)))
        groups_out.append(dict(chunk=c,tokens=token_receipt,rows=rowrecords,bytes={m:len(b) for m,b in blobs.items()},
            active_fraction=sum(z["active"] for z in rowrecords)/(v*len(rows))))
    sizes={}; hashes={}
    for name,items in packets.items():
        start=perf_counter();physical=make_panel(items);times["frame"]+=perf_counter()-start
        path=RAW/o["sha256"]/(stage+"-"+name+".nhp");path.write_bytes(physical)
        saved=path.read_bytes()
        assert saved==physical
        sizes[name]=path.stat().st_size;hashes[name]=sha(saved)
    summary=stats(sizes["full"],sizes["effective"],sizes["raw"],active/(v*2*len(groups)))
    bounds={k:[min(g["bytes"][k] for g in groups_out),max(g["bytes"][k] for g in groups_out)] for k in packets}
    bounds["active_fraction"]=[min(g["active_fraction"] for g in groups_out),max(g["active_fraction"] for g in groups_out)]
    return dict(repo=o["repo"],object_sha=o["sha256"],groups=groups_out,panel_sha256=hashes,directory=12+16*len(groups),stats=summary,
        group_range=bounds),times


def run(stage,proxy):
    if stage=="headers":
        roster=read(HERE/"roster.json")["selected"]
        with ThreadPoolExecutor(4) as ex:
            headers=list(ex.map(lambda r: header(r,proxy),roster))
        save(HERE/"headers.json",headers)
        return
    heads=read(HERE/"headers.json")
    if stage=="holdout":
        subprocess.run(["git","ls-files","--error-unmatch","forecast.json"],cwd=HERE,check=True,stdout=subprocess.DEVNULL)
        committed=subprocess.check_output(["git","show","HEAD:./forecast.json"],cwd=HERE)
        if json.loads(committed)!=read(HERE/"forecast.json"): raise ValueError("Uncommitted forecast")
    results=[];timings=[]
    with compiled_oracle() as oracle:
        for h in heads:
            data,sec=panel(h,h["sample"][:4] if stage=="pilot" else h["sample"][4:],proxy,oracle,stage)
            print(stage,data["repo"],data["stats"],flush=True)
            results.append(data);timings.append(dict(repo=data["repo"],seconds=sec))
        output=dict(oracle=oracle.metadata,panels=results)
    save(HERE/(stage+".json"),output)
    if not (HERE/(stage+"-times.json")).exists():save(HERE/(stage+"-times.json"),timings)
    if stage=="pilot":
        save(HERE/"forecast.json",[dict(repo=p["repo"],object_sha=p["object_sha"],predicted=p["stats"],pilot_group_range=p["group_range"]) for p in results])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["headers","pilot","holdout"]);p.add_argument("--proxy")
    a=p.parse_args();run(a.stage,a.proxy)
