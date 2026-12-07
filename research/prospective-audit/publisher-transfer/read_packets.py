"""Packet-only multiway decisions. The operational and diagnostic reads are separately timed."""
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, permutations
import json
import math
from pathlib import Path
import struct
import time

import numpy as np
from study import GAMMA,HERE, INPUTS,PUBS,QEV,WORK,catalog,menus,read,save,scopes,sha
from reader import evaluate, load_candidates, point
from market_score import certified_softmax
from peak_support import contrast_with_partitions
from native_intervals import WIDTHS,weight_table
from panel_io import UNIT_BITS,WIRE
from panel_reader import raw_consumer
from progressive import unpack_part
from released_readers import qeval
from paired_reference import normalized


def best(scores):
    return min(scores,key=lambda n:(scores[n],n))


def metadata(names,items):
    output={}
    for order in permutations(PUBS):
        output["priority/" + "/".join(order)]=min(names,key=lambda n:order.index(items[n]["publisher"]))
    output["smallest_file"]=min(names,key=lambda n:(items[n]["bytes"],n))
    output["largest_file"]=min(names,key=lambda n:(-items[n]["bytes"],n))
    output["explicit_i1"]=min(names,key=lambda n:(items[n]["publisher"]!="mradermacher",n))
    output["documented_imatrix"]=min(names,key=lambda n:(items[n]["publisher"]=="quantfactory",n))
    return output


def selection(names,pairs,default):
    upper={n:0. for n in names}
    for (a,b),(lo,hi) in pairs.items():
        if lo>hi:raise ValueError("Empty contrast")
        upper[a]=max(upper[a],hi);upper[b]=max(upper[b],-lo)
    good=[n for n in names if upper[n]<=GAMMA]
    pick=default if default in good else (min(good,key=lambda n:(upper[n],n)) if good else None)
    return dict(pick=pick,adequate=good,upper_regret=upper)


def stage(headers,codes,bits,arr,names,parts,default,previous):
    bounds={};refs={}
    for a,b in combinations(names,2):
        cheap=default if default in [a,b] else a
        x=evaluate(headers,codes,bits,arr,[a,b],parts[a,b],True,cheap,previous.get((a,b)))
        bounds[a,b]=x["interval"]
        refs[a+"/"+b]=dict(interval=x["interval"],second_header_requested=x["mass_requested"],unavailable=x["mass_unavailable_rows"])
    return bounds,dict(selection(names,bounds,default),pairs=refs)


def prefix(path,m):
    n,v=m["n"],m["v"];acc=sha256()
    with path.open("rb") as f:
        def take(count):
            raw=f.read(count)
            if len(raw)!=count:raise EOFError("Short native prefix")
            acc.update(raw);return raw
        assert WIRE.unpack(take(WIRE.size))==(b"RBP1",n,v,bytes.fromhex(m["meta"]))
        heads=list(struct.iter_unpack("<ff",take(8*n)));codes=np.zeros((n,v),dtype="<u2")
        for bits,step in zip(WIDTHS,UNIT_BITS):
            for i in range(n):codes[i]=(codes[i]<<step)|unpack_part(take((v*step+7)//8),step,v)
            receipt=m["prefix"][str(bits)]
            assert f.tell()==receipt["bytes"] and acc.hexdigest()==receipt["sha256"]
            yield bits,heads,codes,f.tell()


def full(path,m):
    raw=path.read_bytes();n,v=m["n"],m["v"];stride=8+2*(v+v%2)
    assert len(raw)==44+n*stride and sha256(raw).hexdigest()==m["native_sha256"]
    assert WIRE.unpack_from(raw)==(b"R16A",n,v,bytes.fromhex(m["meta"]))
    off=[44+i*stride for i in range(n)]
    return [struct.unpack_from("<ff",raw,i) for i in off],[np.frombuffer(raw,"<u2",v,i+8) for i in off],len(raw)


def midpoint(heads,codes,bits,logs):
    vals={n:[] for n in logs}
    for i,((s,_),words) in enumerate(zip(heads,codes)):
        if 2**-30<=s<=32/65535:
            lo,hi=weight_table(float(s),bits)
            mass=(lo[words]+hi[words]);mass/=mass.sum()
        else:mass=np.full(len(words),1/len(words))
        for n,lp in logs.items():vals[n].append(float(-np.sum(mass*lp[i])))
    return {n:math.fsum(v)/len(v) for n,v in vals.items()}


def query(folder,m,work,fam,names,docs,i,cap):
    t=time.perf_counter();arr,cbytes,dig=load_candidates(work,fam,names,docs,cap,i);loadtime=time.perf_counter()-t
    q=point(folder/"qeval.bin",m,arr,QEV);default=q["pick"]
    t=time.perf_counter()
    # A triple contains each candidate in two contrasts. Its floating partition
    # enclosure is a function of this single candidate, independent of its rival.
    partitions={n:[certified_softmax(row)[2] for row in arr[n]] for n in names}
    parts={(a,b):[contrast_with_partitions(x.astype(float),y.astype(float),za,zb)
                   for x,y,za,zb in zip(arr[a],arr[b],partitions[a],partitions[b])]
           for a,b in combinations(names,2)}
    prep=time.perf_counter()-t
    t=time.perf_counter();previous={};trace={}
    for bits,heads,codes,volume in prefix(folder/"prefix.bin",m):
        previous,x=stage(heads,codes,bits,arr,names,parts,default,previous)
        trace[str(bits)]=x
        if x["pick"] is not None:break
    online=time.perf_counter()-t
    progressive=dict(x,bits=bits,trace=trace,teacher_bytes=q["bytes"]+volume,
                     seconds=loadtime+q["seconds"]+prep+online)
    t=time.perf_counter();heads,codes,size=full(folder/"native.bin",m)
    _,y=stage(heads,codes,16,arr,names,parts,default,{})
    direct=dict(y,teacher_bytes=q["bytes"]+size,seconds=loadtime+q["seconds"]+prep+time.perf_counter()-t)
    t=time.perf_counter();heads,codes,size=full(folder/"native.bin",m)
    vals={n:math.fsum(raw_consumer(z[j],heads[j],codes[j]) for j in range(len(heads)))/len(heads) for n,z in arr.items()}
    stock=dict(scores=vals,pick=best(vals),teacher_bytes=size,seconds=loadtime+time.perf_counter()-t)
    t=time.perf_counter();logs={n:normalized(z) for n,z in arr.items()};lp_time=time.perf_counter()-t
    mids={}
    for target in WIDTHS:
        t=time.perf_counter()
        for bits,heads,codes,size in prefix(folder/"prefix.bin",m):
            if bits==target:break
        vals=midpoint(heads,codes,bits,logs)
        mids[str(bits)]=dict(scores=vals,pick=best(vals),teacher_bytes=size,
                             seconds=loadtime+lp_time+time.perf_counter()-t,
                             shared_teacher_bytes=q["bytes"]+size)
    return dict(names=names,cap=direct["teacher_bytes"],candidate_bytes=cbytes,candidate_sha256=dig,
                common_seconds=loadtime,preparation_seconds=prep,qeval=q,progressive=progressive,
                direct=direct,stock=stock,midpoints=mids,metadata=metadata(names,catalog()))


def process_family(job):
    fam,phase,binding=job
    pre=read(HERE/"preflight.json");cap=read(WORK/"capture.json");prod=read(WORK/"production.json")
    docs=read(INPUTS)["dataset"]["documents"];results={}
    work=WORK/"partial-locks"
    qeval(QEV)
    group=pre["families"][fam]
    for sid,i,j in scopes():
        for mid,names in menus(group["candidates"]):
            primary_triple="-" not in sid and mid=="all"
            if primary_triple!=(phase=="primary_triple"):continue
            key="/".join([fam,sid,mid]);path=work/(key.replace("/","_")+".json")
            if path.exists():
                prior=read(path)
                if prior["binding"]!=binding:raise ValueError("Different inputs for resumable prediction")
                results[key]=prior["result"];continue
            reasons=[n for n in names if n in group["errors"]]
            reasons += [n for n in [fam+"-teacher",*names] if n in cap["failures"]]
            if reasons:r=dict(status="failed",invalid_files=sorted(set(reasons)),names=names)
            else:
                folder=WORK/fam/"packets"/sid;m=read(folder/"manifest.json")
                assert sha(folder/"manifest.json")==prod["families"][fam]["scopes"][sid]["manifest_sha256"]
                assert sha(folder/"meta.json")==m["meta"]
                r=dict(status="ok",**query(folder,m,WORK,fam,names,docs[i:j],i,cap))
            temp=path.with_suffix(".tmp");save(temp,dict(binding=binding,result=r));temp.replace(path)
            results[key]=r
            print(key,"packet decisions recorded",flush=True)
    return results


def run():
    binding=dict(inputs=sha(INPUTS),preflight=sha(HERE/"preflight.json"),reader=sha(Path(__file__)),
                 shared=sha(HERE/"study.py"),production=sha(WORK/"production.json"),capture=sha(WORK/"capture.json"))
    families=list(read(HERE/"preflight.json")["families"]);(WORK/"partial-locks").mkdir(exist_ok=True)
    all_results={}
    for fam in families:
        all_results.update(process_family((fam,"primary_triple",binding)))
    with ProcessPoolExecutor(max_workers=2) as pool:
        for part in pool.map(process_family,[(fam,"secondary_or_pair",binding) for fam in families]):
            all_results.update(part)
    save(HERE/"predictions.json",dict(binding=binding,gamma=GAMMA,
         timing=dict(primary_triple_workers=1,other_family_workers_at_most=2,within_query_threads_qeval=1),
         tasks=all_results))


if __name__=="__main__":run()

