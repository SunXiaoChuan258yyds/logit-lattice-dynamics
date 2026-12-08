"""Three scores on the frozen Flash sample and three shared-read native service trials."""
import argparse
from collections import Counter
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
from time import perf_counter,process_time

for n in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[n]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
FLASH=HERE.parent
EXTERNAL=FLASH.parent
def module(key,p):
    spec=importlib.util.spec_from_file_location(key,p);m=importlib.util.module_from_spec(spec)
    sys.modules[key]=m;spec.loader.exec_module(m)
    return m
F=module("flashsource",FLASH/"acquire.py")
CROSS=EXTERNAL/"cross-evaluator"
sys.path.insert(0,str(CROSS))
from codec import pack,unpack,retained,frame
from serving import service_pack,service_read,score,bits
from native_oracle import compiled_oracle,subset,NAMES,SOURCE,ZIG
sys.path.insert(0,str(F.ROOT/"research/prospective-audit/native/orbits"))
from check_cpp_writer import compiled_writer

DEST=F.RAW/"scorer-transfer"
V=248077
MODES=("literal","lossless","effective","service")


def clock():
    return perf_counter(),process_time()
def elapsed(start):
    return dict(wall=perf_counter()-start[0],cpu=process_time()-start[1])
def timing(t,k,s):
    for name,val in elapsed(s).items():t.setdefault(k,Counter())[name]+=val
def write(p,b):
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():assert p.read_bytes()==b,p
    else:p.write_bytes(b)
def putjson(p,x):
    write(p,(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+"\n").encode())


def load_inputs():
    valid=np.array(F.read(F.RAW/"vocab.json")["valid_token_ids"])
    meta=F.read(FLASH/"frame.json"); seqs={x["id"]:x["token_ids"] for x in F.read(F.RAW/"corpus/wiki2-scored-inputs.json")["cases"]}
    recs={};times={}
    valids={}
    for who in ("teacher","A","B"):
        logs=F.read(FLASH/(who+"-rows.json"))["rows"]; st=clock()
        for q in logs:
            c,i=q["case"],q["scored_index"]
            blob=(F.RAW/"rows"/who/(c+"-"+str(i)+".bin")).read_bytes()
            assert F.DIG(blob)==q["payload_sha256"]
            z=np.frombuffer(blob,dtype="<f4")[valid]
            assert F.DIG(z.tobytes())==q["valid_sha256"] and np.isfinite(z).all()
            valids.setdefault((c,i),{})[who]=z
        times[who]=elapsed(st)
    for c,v in meta["docs"].items():
        for i in v["positions"]:
            tok=np.array([seqs[c][i],seqs[c][i+1]])
            pair=np.searchsorted(valid,tok);assert np.array_equal(valid[pair],tok)
            recs[c,i]=dict(row=valids[c,i],target=int(pair[1]),input=int(pair[0]))
    return meta,recs,times


def encode_native(meta,r,recs,writer):
    total={}; prices={k:0 for k in MODES}; receipts={}; bitmaps=Counter()
    for case,m in meta["docs"].items():
        positions=m["positions"];targets=[recs[case,i]["target"] for i in positions]
        h=frame(int(case.split("_r")[1]),positions,targets,m["files"]["teacher"]["sha256"],V)
        blobs={mode:bytearray(h) for mode in MODES}
        for i,t in zip(positions,targets):
            key=(case,i);st=clock();raw=writer(recs[key]["row"]["teacher"]).tobytes();timing(total,"source_writer",st)
            assert len(raw)==8+2*(V+1) and raw[-2:]==b"\x00\x00"
            _,lp,ids=subset(raw,V)
            st=clock();values={"literal":b"R"+raw};timing(total,"literal",st)
            st=clock();values["lossless"]=pack(raw);timing(total,"lossless",st)
            st=clock();eff,n=retained(raw,t,V);values["effective"]=pack(eff);timing(total,"effective",st)
            st=clock();values["service"]=service_pack(raw,t,V);timing(total,"service",st)
            assert n==len(ids) and unpack(values["lossless"],V)==raw
            bitmaps[values["service"][:1].decode()]+=1
            r[key]=dict(active=n,label_active=bool(lp[t]>-16),target=t,raw_sha256=F.DIG(raw),rows={})
            for mode,b in values.items():
                blobs[mode].extend(struct.pack("<I",len(b))+b); r[key]["rows"][mode]=dict(bytes=len(b),sha256=F.DIG(b))
        receipts[case]={}
        for mode,b in blobs.items():
            disk=DEST/(case+"."+mode)
            DEST.mkdir(exist_ok=True,parents=True)
            with tempfile.TemporaryDirectory(dir=DEST) as temp:
                path=Path(temp)/"packet.bin"
                st=clock();path.write_bytes(b);timing(total,mode+"_disk",st)
                if disk.exists():assert disk.read_bytes()==b
                else:path.replace(disk)
            receipts[case][mode]=dict(bytes=len(b),sha256=F.DIG(b));prices[mode]+=len(b)
    return dict(physical_bytes=prices,service_modes=dict(bitmaps),receipts=receipts),total


def unpack_doc(mode,case,m,targets):
    data=(DEST/(case+"."+mode)).read_bytes()
    h=frame(int(case.split("_r")[1]),m["positions"],targets,m["files"]["teacher"]["sha256"],V)
    assert data.startswith(h); off=len(h)
    for j in m["positions"]:
        n=struct.unpack_from("<I",data,off)[0];p=memoryview(data)[off+4:off+4+n];off+=4+n
        if mode in ("literal","service"):yield j,service_read(p,V)
        else:yield j,unpack(bytes(p),V)
    assert off==len(data)


def native_read(oracle,mode,sharing,meta,recs,expected=None):
    out={}; starts=clock()
    for case,m in meta["docs"].items():
        tar=[recs[case,i]["target"] for i in m["positions"]]
        for loop in (("A","B"),) if sharing else (("A",),("B",)):
            for i,opened in unpack_doc(mode,case,m,tar):
                for who in loop:
                    val=score(oracle,"service" if mode in ("service","literal") else "raw",opened,recs[case,i]["row"][who],recs[case,i]["target"])
                    out[case,i,who]=val
    t=elapsed(starts)
    if expected:
        for key,s in out.items():assert bits(s)==bits(expected[key]),(mode,key)
    return out,t


def radiance_ref(recs):
    scr=F.RAW/"score-radiance.py";sha=F.read(EXTERNAL/"prior-art/october.json")["files"]["tools/score.py"]["retrieved_sha256"]
    assert F.DIG(scr.read_bytes())==sha
    src=module("radiance_scoring",scr)
    ids_dtype=np.dtype([("id","<i4"),("lp","<f4")])
    h=[];stats=[];tokens=[];docs=[];ties=[];deltas={};truth={}
    for j,((case,i),data) in enumerate(recs.items()):
        z=data["row"]["teacher"].astype(float);z-=z.max();z-=np.log(np.exp(z).sum())
        order=np.argsort(-z,kind="stable");head=order[:512];p=np.exp(z);tailp=p.copy();tailp[head]=0
        ref=np.empty(512,dtype=ids_dtype);ref["id"]=head;ref["lp"]=z[head];h.append(ref)
        target=data["target"]
        # rows.f32 carries true-token NLL, full teacher entropy, and omitted probability.
        stats.append([-z[target],-np.sum(p*z),tailp.sum()]);tokens.extend((data["input"],target))
        docs.append(dict(tokens=2,score_from=0,source=case,row0=j));ties.append(bool(z[head[-1]]==z[order[512]]))
        truth[case,i]={}
        for who in ("A","B"):
            q=data["row"][who].astype(float);q-=q.max();q-=np.log(np.exp(q).sum())
            truth[case,i][who]=float(np.sum(p*(z-q)))
    directory=DEST/"radiance-reference";directory.mkdir(exist_ok=True,parents=True)
    write(directory/"top.bin",np.stack(h).tobytes());write(directory/"gen.u8",bytes([1])*len(recs))
    write(directory/"rows.f32",np.array(stats,dtype="<f4").tobytes());write(directory/"tokens.i32",np.array(tokens,dtype="<i4").tobytes())
    putjson(directory/"kld.json",dict(format="radiance-kld-top-1",n_vocab=V,top=512,rows=len(recs),docs=docs))
    r=src.Reference(str(directory));assert r.n_docs==40
    for j,(key,d) in enumerate(recs.items()):
        deltas[key]={w:float(r.score_rows(j,0,d["row"][w][None,:])[0][0]) for w in ("A","B")}
    return truth,deltas,dict(source_sha256=sha,rows=40,boundary_ties=sum(ties),tie_policy="smallest valid ID first",
        min_teacher_tail_mass=float(np.min(np.asarray(stats)[:,2])),max_teacher_tail_mass=float(np.max(np.asarray(stats)[:,2])),
        artifacts={p.name:dict(bytes=p.stat().st_size,sha256=F.DIG(p.read_bytes())) for p in sorted(directory.iterdir())})


def contrast(s):return s["A"]-s["B"]
def run():
    meta,recs,rawtimes=load_inputs();native_rec={}
    with compiled_writer(SOURCE,ZIG) as (writer,wmeta),compiled_oracle() as oracle:
        manifest,writetime=encode_native(meta,native_rec,recs,writer)
        reference,_=native_read(oracle,"literal",True,meta,recs)
        timings=[]
        for rep in range(3):
            modes=MODES[rep:]+MODES[:rep]
            entry={}
            for sharing in ((True,False) if rep%2==0 else (False,True)):
                for mode in modes:
                    _,v=native_read(oracle,mode,sharing,meta,recs,reference)
                    entry.setdefault("shared" if sharing else "separate",{})[mode]=v
            timings.append(entry)
        ometa=oracle.metadata
    dense,radiance,radmeta=radiance_ref(recs)
    official=F.read(FLASH/"reveal.json")
    out={};all_delta={k:[] for k in ("dense","native","radiance")}
    for case,m in meta["docs"].items():
        rows=[];doc={k:[] for k in all_delta}
        for index,i in enumerate(m["positions"]):
            k=case,i
            raw=official["docs"][case]["rows"][index]
            for q in ("A","B"):assert abs(dense[k][q]-raw["official_"+q])<1e-9
            native={q:reference[case,i,q]["kld"] for q in ("A","B")}
            vals=dict(dense=dense[k],native=native,radiance=radiance[k])
            diffs={mode:contrast(s) for mode,s in vals.items()}
            for mode,v in diffs.items():doc[mode].append(v);all_delta[mode].append(v)
            rows.append(dict(position=i,loss=vals,delta=diffs,all_native_fields={q:reference[case,i,q] for q in ("A","B")},
                             native_record=native_rec[k]))
        out[case]=dict(rows=rows,delta={k:math.fsum(v)/len(v) for k,v in doc.items()})
    result=dict(documents=out,pooled_delta={k:math.fsum(v)/len(v) for k,v in all_delta.items()},
                oracle=ometa,writer=wmeta,radiance=radmeta,native_manifest=manifest,fields=NAMES,comparisons_per_method=80*len(NAMES))
    putjson(HERE/"scores.json",result)
    timing_path=HERE/"timing.json"
    fresh=dict(input_once_s=rawtimes,writer_s=writetime,rounds=timings,wall_cpu_units="seconds; warm filesystem; two real candidates, captured FP32 in memory")
    if not timing_path.exists():putjson(timing_path,fresh)
    print("Verified 80 x 12 fields in all four formats, three paired trials")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--fetch-scorer",action="store_true",help="retrieve the pinned 7908-byte CC BY 4.0 reference")
    cli.add_argument("--proxy")
    options=cli.parse_args()
    if options.fetch_scorer:
        manifest=F.read(EXTERNAL/"prior-art/october.json")
        url=manifest["repo"]+"/resolve/"+manifest["revision"]+"/tools/score.py"
        response=F.client(options.proxy).get(url,timeout=30)
        response.raise_for_status()
        assert F.DIG(response.content)==manifest["files"]["tools/score.py"]["retrieved_sha256"]
        write(F.RAW/"score-radiance.py",response.content)
    else:
        run()
