"""Packet-only reader. It never opens the historical dense teacher or an escrow array."""
import argparse
import hashlib
import itertools
import math
import time

import numpy as np

from archive import FILES,HERE,QEV,WORK,read,save,sha
from reader import evaluate,point
from read_packets import full,prefix,selection
from panel_reader import raw_consumer
from market_score import certified_softmax
from peak_support import contrast_with_partitions


def candidate(fam,n):
    path=WORK/"capture"/(fam+"-"+n)
    cap=read(path/"complete.json");pre=read(path/"preflight.json")
    assert cap["preflight"]==sha(path/"preflight.json")
    rows=[];volume=0;dig=hashlib.sha256()
    for d in cap["documents"]:
        f=path/(d["case"]+".npy")
        assert d["sha256"]==sha(f) and f.stat().st_size==d["bytes"]
        rows.extend(np.load(f,mmap_mode="r",allow_pickle=False));volume+=d["bytes"]
        dig.update(bytes.fromhex(d["sha256"]))
    return rows,dict(candidate_input_bytes=volume,documents_sha256=dig.hexdigest(),signature=pre["named_tensors_sha256"])


def scope_dirs(fam):
    if fam=="gpt2":return {"all":(0,8,FILES[fam])}
    # Additional mixed-preset file is admitted only on the all-row secondary scope.
    return {"all":(0,168,FILES[fam]),"other":(0,88,FILES[fam][:-1]),"wiki":(88,168,FILES[fam][:-1])}


def pair(fold,m,arr,a,b,za,zb):
    names=[a,b];start=time.perf_counter()
    parts=[contrast_with_partitions(x.astype(float),y.astype(float),p,q) for x,y,p,q in zip(arr[a],arr[b],za,zb)]
    prep=time.perf_counter()-start;prev=None;curve={}
    for bits,heads,codes,size in prefix(fold/"prefix.bin",m):
        tick=time.perf_counter()
        result=evaluate(heads,codes,bits,arr,names,parts,True,a,prev)
        prev=result["interval"];curve[str(bits)]=dict(interval=prev,bytes=size,seconds=time.perf_counter()-tick,
                used_normalizer=result["mass_requested"],unavailable=result["mass_unavailable_rows"])
    tick=time.perf_counter();heads,codes,size=full(fold/"native.bin",m)
    r=evaluate(heads,codes,16,arr,names,parts,True,a)
    return dict(preparation_seconds=prep,curve=curve,direct=dict(interval=r["interval"],bytes=size,
        seconds=time.perf_counter()-tick),actual_elapsed_seconds=time.perf_counter()-start)


def scope(fam,sid,a,b,names):
    path=WORK/"packets"/fam/sid;m=read(path/"manifest.json")
    prod=read(WORK/"producer.json")["families"][fam]["scopes"][sid]
    assert sha(path/"manifest.json")==prod["manifest_sha256"] and sha(path/"meta.json")==m["meta"]
    assert read(path/"meta.json")["names"]==[]
    tick=time.perf_counter();arr={};rec={};failed={}
    for n in names:
        try:
            values,desc=candidate(fam,n)
            arr[n]=values[a:b];rec[n]=desc
        except FileNotFoundError as ex:failed[n]=ex.filename
    t_load=time.perf_counter()-tick
    cand=sorted(arr)
    d=WORK/"packet-decisions"/fam/sid;d.mkdir(parents=True,exist_ok=True)
    tick=time.perf_counter()
    q=point(path/"qeval.bin",m,arr,QEV)
    heads,codes,volume=full(path/"native.bin",m)
    stock={k:math.fsum(raw_consumer(row,heads[i],codes[i]) for i,row in enumerate(z))/len(z) for k,z in arr.items()}
    stock_time=time.perf_counter()-tick-q["seconds"]
    tick=time.perf_counter()
    partitions={k:[certified_softmax(row)[2] for row in z] for k,z in arr.items()}
    pt=time.perf_counter()-tick; pairs={}
    for left,right in itertools.combinations(cand,2):
        part_path=d/(left+"_"+right+".json")
        binding=dict(m=sha(path/"manifest.json"),left=rec[left]["documents_sha256"],right=rec[right]["documents_sha256"],reader=sha(Path(__file__)))
        if part_path.exists():
            result=read(part_path);assert result["binding"]==binding
        else:
            result=dict(binding=binding,numbers=pair(path,m,arr,left,right,partitions[left],partitions[right]))
            save(part_path,result)
        pairs[(left,right)]=result["numbers"]
        print(fam,sid,left,right,"packet comparisons",flush=True)
    ms={}
    subsets=[(n,"pair") for n in itertools.combinations(names,2)]
    if fam=="qwen" and sid=="all":
        subsets.extend([(names[:-1],"primary"),(names,"mixed")])
    else:subsets.append((names,"full"))
    for subset,kind in subsets:
        label=kind+"-"+"+".join(sorted(subset))
        if any(k not in arr for k in subset):
            ms[label]=dict(status="failed",names=list(subset),missing=[k for k in subset if k not in arr])
            continue
        order=sorted(subset);default=min(order,key=lambda k:(q["means"][k],k));native=min(order,key=lambda k:(stock[k],k))
        keys=list(itertools.combinations(order,2));one=pairs[keys[0]]
        def decision(which):
            bounds={k:(pairs[k]["direct"] if which=="direct" else pairs[k]["curve"][which])["interval"] for k in keys}
            return selection(order,bounds,default)
        trace={};sel=None
        for width,field in one["curve"].items():
            trace[width]=decision(width)
            if trace[width]["pick"] is not None:
                sel=width;break
        final=sel or list(one["curve"])[-1]
        ms[label]=dict(status="ok",names=order,qeval=default,native_point=native,trace=trace,
            bits=int(final),progressive=trace[final],direct=decision("direct"),qeval_bytes=q["bytes"],native_bytes=volume,
            total_progressive_bytes=q["bytes"]+one["curve"][final]["bytes"])
    return dict(family=fam,scope=sid,manifest=sha(path/"manifest.json"),models=rec,failed=failed,qeval=q,
        native_point=stock,native_point_seconds=stock_time,candidate_load_seconds=t_load,partition_seconds=pt,
        pairs={"/".join(k):v for k,v in pairs.items()},menus=ms)


if __name__=="__main__":
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument("family",choices=FILES);args=p.parse_args()
    for sid,(a,b,ns) in scope_dirs(args.family).items():
        nums=scope(args.family,sid,a,b,ns)
        save(WORK/"packet-decisions"/args.family/(sid+".json"),nums)
