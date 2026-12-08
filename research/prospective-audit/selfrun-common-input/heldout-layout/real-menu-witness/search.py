"""Search finite FP32 teachers against the eight frozen LFM RFC menus."""
import argparse
import gzip
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
HELD=HERE.parent
STUDY=HELD.parent
ROOT=STUDY.parents[2]
WORK=ROOT.parent/"selfrun-common-input/heldout-layout/lfm350"
MIX=STUDY/"census/mixed-record"
LOCK="fffcff0cbcb4f53d1ff1ddbb2ff4f61681390589"
FORECAST="75ad85a9ea839481aab861fb4192bfe844fee85a"
sys.path.insert(0,str(MIX))
from mixed_record import r
from market_score import certified_softmax,opened_bounds
spec=importlib.util.spec_from_file_location("producer_bitmap",MIX/"bitmap/run.py")
bm=importlib.util.module_from_spec(spec)
spec.loader.exec_module(bm)


def load(path):
    return json.loads(path.read_bytes())


def sha(data):
    return sha256(data).hexdigest()


def bind(path,commit):
    data=subprocess.check_output(["git","-C",ROOT,"show",commit+":"+path.relative_to(ROOT).as_posix()])
    assert data==path.read_bytes(),path
    return sha(data)


def physical_row(runtime,row,k):
    torch,api=runtime
    head=api["topk_of"](torch.from_numpy(row).log_softmax(-1),k)
    ids=head.ids.numpy()
    mask=np.zeros(len(row),dtype=np.uint8);mask[ids]=1
    return (head.tail.numpy().astype("<f4").tobytes()+np.packbits(mask,bitorder="little").tobytes()+
            head.logprobs.numpy()[np.argsort(ids)].astype("<f4").tobytes())


def ordered(original,ids,contrast):
    omitted=np.ones(len(original),dtype=bool);omitted[ids]=False
    ix=np.flatnonzero(omitted)
    return ix[np.lexsort((ix,-contrast[ix]))]


def fbits(value):
    return int(np.asarray(value,dtype="<f4").view("<u4"))


def construct(original,ids,order,recipe):
    z=original.copy()
    if recipe["mode"]=="source":return z
    if recipe["mode"] in ("fill","split"):
        vals=np.array(recipe["bits"],dtype="<u4").view("<f4")
        n=recipe["full"]
        z[order]=vals[2];z[order[:n]]=vals[0]
        if n<len(order):z[order[n]]=vals[1]
        if recipe["mode"]=="split":
            hi=np.array(recipe["upper_bits"],dtype="<u4").view("<f4")
            prefix_ids=order[:n] if recipe["arrangement"]=="objective" else np.sort(order[:n])
            z[prefix_ids[:recipe["prefix"]]]=hi[0]
            z[order[n]]=hi[1] if recipe["residual_upper"] else vals[1]
    else:
        vals=np.sort(original[order].astype(float))[::-1]+recipe["shift"]
        z[order]=np.minimum(vals,recipe["bound"]).astype("<f4")
    return z


def projected(original,ids,order,contrast):
    threshold=float(original[ids].min())
    scaled=np.exp(original.astype(float)-threshold)
    mass=math.fsum(scaled[order])
    denom=math.fsum(scaled)
    def extra(cap):
        n,rest=divmod(mass,cap);n=int(n)
        objective=cap*math.fsum(contrast[order[:n]])
        if n<len(order):objective+=rest*contrast[order[n]]
        return (objective-math.fsum(scaled[order]*contrast[order]))/denom
    return threshold,mass,extra(1.)


def find(original,ids,contrast,runtime,expected,split):
    order=ordered(original,ids,contrast)
    threshold,mass,upper=projected(original,ids,order,contrast)
    top=int(np.argmax(original))
    anchor=lambda z:float(runtime[0].from_numpy(z).log_softmax(-1)[top])
    authentic=anchor(original)
    assert physical_row(runtime,original,len(ids))==expected
    trials=[]
    p=lambda z:(lambda a:a/a.sum())(np.exp(z.astype(float)-float(z.max())))
    base=float(p(original)@contrast)
    best=(0.,dict(mode="source"))
    for fraction in (.999,.99,.95,.9,None):
        offset=0.
        lo,hi=-.1,(min(.1,-math.log(fraction)-.000002) if fraction else .03)
        if fraction is not None:
            full=int(mass//fraction)
            assert full<len(order)
            residual=max(mass-full*fraction,math.exp(-55))
        ends={}
        for step in range(32):
            if fraction is None:
                recipe=dict(mode="permutation",shift=offset,bound=threshold-.0001)
            else:
                recipe=dict(mode="fill",full=full,bits=[fbits(threshold+math.log(fraction)+offset),
                            fbits(threshold+math.log(residual)+offset),fbits(threshold-55+offset)])
            candidate=construct(original,ids,order,recipe)
            assert np.all(np.isfinite(candidate)) and candidate[order].max()<threshold
            observed=anchor(candidate)
            entry=dict(cap=fraction,step=step,shift=offset,peak_logprob=observed,recipe=recipe)
            trials.append(entry)
            if observed==authentic:
                payload=physical_row(runtime,candidate,len(ids))
                entry["wire_sha256"]=sha(payload)
                if payload==expected:
                    gain=float(p(candidate)@contrast-base)
                    entry.update(status="physical match",gain=gain)
                    if gain>best[0]:best=(gain,recipe)
                    break
                entry["status"]="wire mismatch given matching peak"
                break
            entry["status"]="paid peak differs"
            if observed>authentic:lo=offset
            else:hi=offset
            ends["lo" if observed>authentic else "hi"]=recipe
            offset=(lo+hi)/2
        if split and best[0]<.9*upper and fraction is not None and set(ends)=={"lo","hi"}:
            for layout in ("objective","token-id"):
                for residual_upper in (False,True):
                    low_index,high_index=0,full
                    while low_index<=high_index:
                        middle=(low_index+high_index)//2
                        recipe=dict(mode="split",full=full,bits=ends["lo"]["bits"],upper_bits=ends["hi"]["bits"],
                                    prefix=middle,residual_upper=residual_upper,arrangement=layout)
                        candidate=construct(original,ids,order,recipe)
                        assert candidate[order].max()<threshold
                        observed=anchor(candidate)
                        entry=dict(cap=fraction,step="split",peak_logprob=observed,recipe=recipe)
                        trials.append(entry)
                        if observed==authentic:
                            payload=physical_row(runtime,candidate,len(ids))
                            entry["wire_sha256"]=sha(payload)
                            if payload==expected:
                                gain=float(p(candidate)@contrast-base)
                                entry.update(status="physical match",gain=gain)
                                if gain>best[0]:best=(gain,recipe)
                                break
                            entry["status"]="wire mismatch given matching peak"
                            break
                        entry["status"]="paid peak differs"
                        if observed>authentic:low_index=middle+1
                        else:high_index=middle-1
                    if best[0]>=.9*upper:break
                if best[0]>=.9*upper:break
        if best[0]>=.9*upper:break
    return dict(recipe=best[1],gain=best[0],relaxed_gain=upper,tail_in_cutoff_units=mass,cutoff=threshold,
                reference_peak_logprob=authentic,attempts=trials,
                sha256=sha(construct(original,ids,order,best[1]).tobytes()))


def run(out,split):
    protocol=bind(HERE/"PROTOCOL.md",LOCK)
    forecast_sha=bind(HELD/"lfm350-forecast.json",FORECAST)
    forecast=load(HELD/"lfm350-forecast.json")
    packets=load(HELD/"lfm350-packets.json")
    reveal=load(HELD/"lfm350-reveal.json")
    scope=forecast["scopes"]["rfc"]
    assert len(scope["decisions"])==84 and reveal["forecast_sha256"]==forecast_sha
    menus={k:sorted(k.split("/"),key=reveal["scopes"]["rfc"]["kl"].get) for k,rec in scope["decisions"].items() if not rec["eligible"]["bitmap.avx2"]}
    assert len(menus)==8 and len(scope["documents"])==6 and len(scope["rows"])==12
    frame=load(WORK/"rows.json")["rows"]
    rowsha=r.digest(WORK/"rows.json")
    assert rowsha==packets["rows_sha256"]==forecast["rows_sha256"]
    names={"teacher":packets["teacher_array_sha256"],**forecast["candidates"]}
    assert all(r.digest(WORK/(n+".npy"))==s for n,s in names.items())
    x={n:np.load(WORK/(n+".npy"),allow_pickle=False) for n in names}
    assert all(z.shape==(24,65536) and z.dtype==np.float32 and np.isfinite(z).all() for z in x.values())
    torch,api=runtime=r.qeval(r.QEV)
    t=packets["torch"]
    assert t["version"]==torch.__version__ and t["git"]==torch.version.git_version and t["capability"]==torch.backends.cpu.get_cpu_capability()=="AVX2"
    assert r.digest(Path(torch.__file__).parent/"lib/torch_cpu.dll")==t["binary"] and r.digest(r.QEV)==t["qeval_sha256"] and torch.get_num_threads()==1
    documents={}
    for doc in scope["documents"]:
        idx=[i for i in scope["rows"] if frame[i]["doc"]==doc]
        path=WORK/"packets"/(doc+".pure")
        data=path.read_bytes()
        rec=packets["files"][doc]["pure"]
        decoded=bm.read_doc(path,"pure",doc,2,65536,rowsha,rec)
        stride=(len(data)-bm.r.WIRE.size)//2
        documents[doc]=[(i,item[1],data[bm.r.WIRE.size+j*stride:bm.r.WIRE.size+(j+1)*stride]) for j,(i,item) in enumerate(zip(idx,decoded,strict=True))]
    worlds={"source":x["teacher"].copy()}
    schemes={}
    for a,b in sorted({tuple(v[:2]) for v in menus.values()}):
        z=x["teacher"].copy();rows={}
        for doc,entries in documents.items():
            for i,ids,expected in entries:
                contrast=x[b][i].astype(float)-x[a][i].astype(float)
                rec=find(z[i],ids,contrast,runtime,expected,split)
                rows[str(i)]=rec
                z[i]=construct(z[i],ids,ordered(z[i],ids,contrast),rec["recipe"])
        schemes[a+"-"+b]=rows
        worlds[a+"-"+b]=z
    physical={}
    with TemporaryDirectory(prefix="lfm-real-") as f,r.compiled_writer(r.WRITER,r.ZIG) as (emit,provenance):
        tmp=Path(f)
        assert all(provenance[k]==packets["writer"][k] for k in ("row_dll_sha256","upstream_source_sha256","ucrtbase_sha256","zig_sha256"))
        for key,z in worlds.items():
            physical[key]={}
            for doc,entries in documents.items():
                idx=[i for i,_,_ in entries]
                words=[emit(z[i]) for i in idx]
                natives=(4,np.stack([w[:4].view("<f4") for w in words]),np.stack([(w[4:4+65536]>>12).astype("u1") for w in words]))
                result={}
                for kind in ("pure","mixed"):
                    path=tmp/(key+doc+"."+kind)
                    rec,_=bm.write_doc(path,kind,doc,idx,65536,rowsha,z,natives,runtime)
                    original=(WORK/"packets"/(doc+"."+kind)).read_bytes()
                    assert sha(original)==packets["files"][doc][kind]["sha256"]
                    equal=path.read_bytes()==original
                    if kind=="pure" or key=="source":assert equal
                    result[kind]=dict(**rec,equals_authentic=equal)
                physical[key][doc]=result
    # KL(t||a) = KL(t||a)-KL(t||t); the contrast enclosure supplies certified absolute losses.
    scores={}
    indices=scope["rows"]
    candidate_names=sorted(forecast["candidates"])
    parts={a:{i:certified_softmax(x[a][i])[2] for i in indices} for a in candidate_names}
    for key,z in worlds.items():
        soft={i:certified_softmax(z[i]) for i in indices}
        scores[key]={a:r.intervals([opened_bounds(soft[i],x[a][i].astype(float),z[i].astype(float),parts[a][i],soft[i][2]) for i in indices]) for a in candidate_names}
    obj=dict(protocol=LOCK,protocol_sha256=protocol,forecast=FORECAST,forecast_sha256=forecast_sha,menu_source=menus,
             torch=t,writer=provenance,source_hashes=names,rows_sha256=rowsha,rows=indices,documents=scope["documents"],
             worlds=schemes,physical=physical,loss_enclosures=scores)
    raw=(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    with out.open("xb") as f:f.write(gzip.compress(raw,mtime=0) if out.suffix==".gz" else raw)
    print("worlds",list(scores),"losses",{k:{a:round((l+h)/2,8) for a,(l,h) in v.items()} for k,v in scores.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--common-only",action="store_true",help="Replay the first search without the subset calibration")
    args=p.parse_args()
    run(args.out,not args.common_only)
