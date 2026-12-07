"""Metadata preflight, journaled forwards, and candidate-independent packet production."""
import argparse
from collections import Counter
import ctypes
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
from study import AUDIT, BASE, DLL, HERE, INPUTS, QEV, WORK, WRITER, catalog, read, save, scopes, sha
import audit_weights
from check_cpp_writer import compiled_writer
from inventory import documents
from native_intervals import WIDTHS
from panel_io import UNIT_BITS, WIRE
from progressive import pack_part
from rank_native_api import Model, Runtime
from released_readers import write_packet


def preflight(work):
    rows,pairs,_=documents(BASE/"external-tasks/lambada.parquet",work/"wiki.parquet")
    assert rows==read(INPUTS)["dataset"]["documents"]
    rt=Runtime(DLL)
    records={}; seqs={}; layouts={}; families={}
    for name,item in sorted(catalog().items()):
        try:
            path=work/"weights"/(name+".gguf")
            assert path.stat().st_size==item["bytes"] and sha(path)==item["sha256"]
            signature,tensors,meta=audit_weights.inspect(path)
            arch=meta["general.architecture"]; lexical=meta["tokenizer.ggml.tokens"]
            file_type=meta.get("general.file_type")
            expected_type=15 if item["role"]=="candidate" else (32 if item["file"].lower().endswith("-bf16.gguf") else 1)
            if file_type!=expected_type:raise ValueError(f"Declared GGUF file type {file_type} differs from {expected_type}")
            opt=rt.model_default_params();opt.vocab_only=True;opt.n_gpu_layers=0
            model=rt.model_load_from_file(os.fsencode(path),opt)
            if not model:raise ValueError("Native model load failed")
            try:
                v=rt.model_get_vocab(model);helper=SimpleNamespace(api=rt,vocab=v)
                assert rt.vocab_n_tokens(v)==len(lexical)
                seq=[]
                for d,(ctx,text) in zip(rows,pairs):
                    a=Model.tokens(helper,ctx);b=Model.tokens(helper,text)
                    assert a and b
                    seq.append(dict(index=d["index"],context=a,full=b,aligned=len(b)>len(a) and b[:len(a)]==a))
            finally:rt.model_free(model)
            shape={k:v["shape"] for k,v in tensors.items()}
            if "output.weight" not in shape:shape["output.weight"]=shape["token_embd.weight"]
            layouts[name]=shape;seqs[name]=seq
            records[name]=dict(status="ok",sha256=item["sha256"],signature=signature,architecture=arch,
                               file_type=file_type,imatrix_fields={k:v for k,v in meta.items() if k.startswith("quantize.imatrix.")},
                               geometry={k:v for k,v in meta.items() if k.startswith(arch+".")},
                               vocab=len(lexical),vocab_sha256=audit_weights.h(audit_weights.canonical(lexical)),
                               observed_ids_sha256=audit_weights.h(audit_weights.canonical(seq)),
                               tensor_types=dict(Counter(x["dtype"] for x in tensors.values())))
        except (OSError,ValueError,RuntimeError,AssertionError,KeyError) as e:
            records[name]=dict(status="failed",reason=type(e).__name__+" "+str(e))
    for fam in read(INPUTS)["base_models"]:
        teacher=fam+"-teacher";ref=records[teacher]
        names=sorted(n for n,v in catalog().items() if v["family"]==fam and v["role"]=="candidate")
        errors={}
        for n in names:
            rec=records[n];why=[]
            if ref["status"]!="ok" or rec["status"]!="ok":
                why.append("Failed preflight for teacher or candidate")
            else:
                why += [k+" differs" for k in ("architecture","vocab_sha256","observed_ids_sha256","vocab") if ref[k]!=rec[k]]
                if layouts[n]!=layouts[teacher]:why.append("Tensor shapes differ")
                for k in ref["geometry"].keys() & rec["geometry"].keys():
                    if ref["geometry"][k]!=rec["geometry"][k]:why.append(k+" differs")
            if why:errors[n]=why
        families[fam]=dict(candidates=names,errors=errors)
        if ref["status"]=="ok":save(work/fam/"tokens.json",seqs[teacher])
    save(HERE/"preflight.json",dict(inputs=sha(INPUTS),dll=sha(DLL/"llama.dll"),files=records,families=families))
    for fam,f in families.items():print(fam,f["errors"],flush=True)


def capture(work):
    pre=read(HERE/"preflight.json");rt=Runtime(DLL)
    bind=dict(preflight=sha(HERE/"preflight.json"),inputs=sha(INPUTS)); bound=work/"capture-binding.json"
    if bound.exists():assert read(bound)==bind
    save(bound,bind)
    journal=work/"attempts.jsonl"
    attempted=set(tuple(json.loads(l)) for l in journal.read_text().splitlines()) if journal.exists() else set()
    path=work/"capture.json"
    cap=read(path) if path.exists() else dict(models={},failures={})
    for fam,p in pre["families"].items():
        active=[n for n in p["candidates"] if n not in p["errors"]]
        if not active:continue
        rows=read(work/fam/"tokens.json")
        for n in [fam+"-teacher",*active]:
            if n in cap["models"] or n in cap["failures"]:continue
            fp=work/"weights"/(n+".gguf");rec=pre["files"][n]
            assert sha(fp)==rec["sha256"]
            dest=work/fam/"capture"/n;dest.mkdir(parents=True,exist_ok=True)
            hashes=[];start=time.perf_counter()
            try:
                model=Model(rt,fp,threads=4,context_size=max(len(r["full"]) for r in rows),embeddings=False)
                try:
                    for r in rows:
                        key=(n,r["index"]);f=dest/(str(r["index"])+".npy")
                        if not f.exists():
                            if key in attempted or len(attempted)>=1536:raise ValueError("Registered forward attempt cap")
                            with journal.open("a",encoding="ascii") as out:out.write(json.dumps(key)+"\n")
                            attempted.add(key)
                            length=len(r["context"]);ids=r["full"] if r["aligned"] else r["context"]
                            positions=list(range(length,len(ids))) if r["aligned"] else [length]
                            z=model.decode(ids,positions)[0]
                            if z.shape!=(len(positions),rec["vocab"]) or not np.isfinite(z).all():raise ValueError("Invalid output")
                            tmp=f.with_suffix(".tmp")
                            with tmp.open("wb") as out:np.save(out,z)
                            os.replace(tmp,f)
                        hashes.append(sha(f))
                finally:model.close()
            except (OSError,RuntimeError,ValueError) as e:cap["failures"][n]=str(e)
            cap["models"][n]=dict(seconds=time.perf_counter()-start,array_sha256=hashes,alias_of=None)
            cap["total_attempts"]=len(attempted);save(path,cap);print(n,len(hashes),flush=True)
    cap["total_attempts"]=len(attempted);save(path,cap)


def emit(dest,names,docs,rows):
    dest.mkdir(parents=True,exist_ok=True)
    n=len(rows);v=len(rows[0][1])
    save(dest/"meta.json",dict(names=names,valid=v,rows=[dict(id=str(d["index"]),corpus=d["corpus"]) for d in docs]))
    key=bytes.fromhex(sha(dest/"meta.json"));start=time.perf_counter()
    with (dest/"native.bin").open("wb") as f:
        f.write(WIRE.pack(b"R16A",n,v,key));f.writelines(raw for raw,z in rows)
    stage={};acc=hashlib.sha256()
    with (dest/"prefix.bin").open("wb") as f:
        def put(raw):acc.update(raw);f.write(raw)
        put(WIRE.pack(b"RBP1",n,v,key));put(b"".join(raw[:8] for raw,z in rows))
        words=[np.frombuffer(raw,"<u2",count=v,offset=8) for raw,z in rows]
        for bits,step in zip(WIDTHS,UNIT_BITS):
            for w in words:put(pack_part((w>>(16-bits))&((1<<step)-1),step))
            stage[str(bits)]=dict(bytes=f.tell(),sha256=acc.hexdigest())
        if v%2:put(bytes(2*n))
    native_time=time.perf_counter()-start;start=time.perf_counter()
    write_packet((z for raw,z in rows),"qeval",128,dest/"qeval.bin",QEV)
    m=dict(meta=key.hex(),native_sha256=sha(dest/"native.bin"),prefix=stage,qeval_sha256=sha(dest/"qeval.bin"),n=n,v=v)
    save(dest/"manifest.json",m)
    return dict(native_emit_seconds=native_time,qeval_emit_seconds=time.perf_counter()-start,manifest_sha256=sha(dest/"manifest.json"))


def pack(work,zig):
    import ucrt_log
    pre=read(HERE/"preflight.json");cap=read(work/"capture.json");docs=read(INPUTS)["dataset"]["documents"]
    audit=read(AUDIT/"native/fullword/normalizer/evidence/ucrt-expf.json")
    crt=ctypes.CDLL("ucrtbase.dll");crt._controlfp.argtypes=[ctypes.c_uint,ctypes.c_uint];crt._controlfp.restype=ctypes.c_uint
    log_machine=ucrt_log.capture()
    assert log_machine==read(AUDIT/"native/fullword/normalizer/ucrt-log-tables.json")
    receipt={}
    with compiled_writer(WRITER,zig) as (cpp,build):
        assert build["ucrtbase_sha256"]==audit["ucrt_sha256"]
        for fam,group in pre["families"].items():
            teacher=fam+"-teacher"
            if teacher not in cap["models"] or teacher in cap["failures"]:continue
            start=time.perf_counter();rows=[]
            assert crt._controlfp(0,0)==0x8001f and crt.fegetround()==0
            for d,h in zip(docs,cap["models"][teacher]["array_sha256"]):
                f=work/fam/"capture"/teacher/(str(d["index"])+".npy")
                assert sha(f)==h
                z=np.load(f,allow_pickle=False)[0].copy();rows.append((cpp(z).tobytes(),z))
            assert len(rows)==96
            sec=time.perf_counter()-start
            out={}; escrow=work/fam/"escrow";escrow.mkdir(parents=True,exist_ok=True)
            for sid,i,j in scopes():
                folder=work/fam/"packets"/sid
                out[sid]=emit(folder,group["candidates"],docs[i:j],rows[i:j])
                f=escrow/(sid+".npy");np.save(f,np.stack([z for raw,z in rows[i:j]]))
                out[sid]["escrow_sha256"]=sha(f)
            assert crt._controlfp(0,0)==0x8001f and crt.fegetround()==0
            receipt[fam]=dict(writer_seconds=sec,scopes=out)
            print(fam,"packets complete",flush=True)
    save(work/"production.json",dict(writer=build,families=receipt))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["preflight","capture","pack"]);parser.add_argument("--work",default=WORK,type=Path)
    parser.add_argument("--zig",type=Path)
    a=parser.parse_args()
    if a.mode=="pack":pack(a.work,a.zig)
    else:{"preflight":preflight,"capture":capture}[a.mode](a.work)

