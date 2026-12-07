"""Whole-GGUF and native-token audits, capped model capture, and teacher-only emission."""
import argparse
from collections import Counter
import ctypes
import hashlib
import math
import os
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np

from common import *
import audit_weights
from check_cpp_writer import compiled_writer
from native_intervals import WIDTHS
from panel_io import WIRE,UNIT_BITS
from progressive import pack_part
from rank_native_api import Model,Runtime
from released_readers import write_packet


def audit(args):
    import pyarrow.parquet as pq
    inv=read(HERE/"inputs.json");catalog=selected(); corpus=inv["dataset"]
    if sha(args.work/"lambada.parquet")!=corpus["sha256"]:raise ValueError("Dataset digest")
    texts=pq.read_table(args.work/"lambada.parquet",columns=["text"])["text"].to_pylist()
    docs=corpus["documents"]; rt=Runtime(args.dll);records={};valid={};token_sets={};schemas={}
    for name,x in sorted(catalog.items(),key=lambda v:(v[1]["role"]!="teacher",v[0])):
        path=args.work/"weights"/(name+".gguf")
        try:
            if path.stat().st_size!=x["bytes"] or sha(path)!=x["sha256"]:raise ValueError("Complete GGUF digest")
            sig,table,meta=audit_weights.inspect(path)
            lexical=meta["tokenizer.ggml.tokens"]; arch=meta["general.architecture"]
            geom={k:v for k,v in meta.items() if k.startswith(arch+".")}
            schema={k:d["shape"] for k,d in table.items()}
            if "output.weight" not in schema and "token_embd.weight" in schema:schema["output.weight"]=schema["token_embd.weight"]
            schemas[name]=schema
            opt=rt.model_default_params();opt.vocab_only=True;opt.n_gpu_layers=0
            model=rt.model_load_from_file(os.fsencode(path),opt)
            if not model:raise ValueError("Unsupported native GGUF")
            try:
                v=rt.model_get_vocab(model)
                assert rt.vocab_n_tokens(v)==len(lexical)
                helper=SimpleNamespace(api=rt,vocab=v);seq=[]
                for doc in docs:
                    text=texts[doc["index"]];ctx,word=text.rsplit(" ",1)
                    assert hashlib.sha256(text.encode()).hexdigest()==doc["text_sha256"]
                    a=Model.tokens(helper,ctx);b=Model.tokens(helper,text)
                    if not a or not b:raise ValueError("Empty input")
                    aligned=len(b)>len(a) and b[:len(a)]==a
                    seq.append({"index":doc["index"],"context":a,"full":b,"aligned":aligned})
            finally:rt.model_free(model)
            token_sets[name]=seq
            rec={"status":"ok","gguf":x["sha256"],"signature":sig,"tensors":len(table),"tensor_types":dict(Counter(z["dtype"] for z in table.values())),
                 "file_type":meta.get("general.file_type"),"architecture":arch,"geometry":geom,
                 "vocab":len(lexical),"output_id_sha256":audit_weights.h(audit_weights.canonical(lexical)),
                 "tokenizer_types":dict(Counter(meta.get("tokenizer.ggml.token_type",[]))),
                 "declared_padding_ids":[i for i,t in enumerate(lexical) if "padding" in t.lower() and len(t)<40],
                 "observed_input_sha256":audit_weights.h(audit_weights.canonical(seq))}
            records[name]=rec
        except (KeyError,ValueError,OSError,RuntimeError,AssertionError) as e:
            records[name]={"status":"failed","error":type(e).__name__+": "+str(e)}
    for family in inv["base_models"]:
        teacher=family+"-teacher"; ref=records[teacher]
        if ref["status"]=="ok":save(args.work/family/"tokens.json",token_sets[teacher])
        for fmt in ("Q4_K_S","Q4_K_M"):
            ids=pair(family,fmt);reasons=[]
            for n in [teacher,*ids]:
                if records[n]["status"]!="ok":reasons.append(n+": "+records[n]["error"])
            if not reasons:
                for n in ids:
                    r=records[n]
                    for k in ("output_id_sha256","observed_input_sha256","architecture","vocab"):
                        if r[k]!=ref[k]:reasons.append(n+" differs in "+k)
                    if schemas[n]!=schemas[teacher]:reasons.append(n+" differs in tensor shape")
                    common_keys=set(r["geometry"])&set(ref["geometry"])
                    if any(r["geometry"][k]!=ref["geometry"][k] for k in common_keys):reasons.append(n+" differs in architecture fields")
            valid[family+"/"+fmt]={"files":ids,"reasons":reasons,"equal_named_tensors":not reasons and records[ids[0]]["signature"]==records[ids[1]]["signature"]}
    report={"manifest_sha256":sha(HERE/"inputs.json"),"dll_sha256":sha(args.dll/"llama.dll"),"files":records,"tasks":valid}
    save(HERE/"preflight.json",report)
    print({k:v["reasons"] for k,v in valid.items()},flush=True)


def capture(args):
    p=read(HERE/"preflight.json");rt=Runtime(args.dll);catalog=selected();times={};failures={}
    binding={"preflight":sha(HERE/"preflight.json"),"inputs":sha(HERE/"inputs.json")}
    checkpoint=args.work/"capture-binding.json"
    if checkpoint.exists() and read(checkpoint)!=binding:raise ValueError("Existing capture belongs to a different input lock")
    save(checkpoint,binding)
    journal=args.work/"forward-attempts.jsonl"
    past=set(tuple(v) for v in [__import__("json").loads(x) for x in journal.read_text().splitlines()]) if journal.exists() else set()
    active=sorted({n for k,t in p["tasks"].items() if not t["reasons"] for n in [k.split("/")[0]+"-teacher",*t["files"]]})
    for name in active:
        family=catalog[name]["family"];tokens=read(args.work/family/"tokens.json")
        alias=next((n for n in times if n not in failures and catalog[n]["family"]==family and p["files"][n]["signature"]==p["files"][name]["signature"]),None)
        if alias:
            times[name]=dict(times[alias],alias_of=alias,seconds=0.);continue
        path=args.work/"weights"/(name+".gguf");assert sha(path)==p["files"][name]["gguf"]
        dest=args.work/family/"capture"/name;dest.mkdir(parents=True,exist_ok=True)
        start=time.perf_counter();hashes=[]
        try:
            size=max(len(row["full"]) for row in tokens);model=Model(rt,path,threads=4,context_size=size,embeddings=False)
            try:
                for row in tokens:
                    i=row["index"];f=dest/(str(i)+".npy");key=(name,i)
                    if not f.exists():
                        if key in past:raise ValueError("Registered attempt without a completed output")
                        if len(past)>=960:raise RuntimeError("Registered attempt cap")
                        ids=row["full"] if row["aligned"] else row["context"]
                        positions=list(range(len(row["context"]),len(ids))) if row["aligned"] else [len(ids)]
                        with journal.open("a",encoding="ascii") as j:j.write(__import__("json").dumps(key)+"\n")
                        past.add(key)
                        z=model.decode(ids,positions)[0]
                        if z.shape!=(len(positions),p["files"][name]["vocab"]) or not np.isfinite(z).all():raise ValueError("Invalid output")
                        temp=f.with_suffix(".tmp")
                        with temp.open("wb") as out:np.save(out,z)
                        os.replace(temp,f)
                    hashes.append(sha(f))
            finally:model.close()
        except (ValueError,OSError,RuntimeError) as e:failures[name]=str(e)
        times[name]={"seconds":time.perf_counter()-start,"array_sha256":hashes,"alias_of":None}
        save(args.work/"capture.json",{"models":times,"failures":failures,"total_attempts":len(past)})
        print(name,len(hashes),flush=True)
    save(args.work/"capture.json",{"models":times,"failures":failures,"total_attempts":len(past)})


def emit_scope(dest,names,docs,rows,qsrc):
    dest.mkdir(parents=True,exist_ok=True)
    n=len(rows);v=len(rows[0][1]); meta={"names":names,"valid":v,"rows":[{"id":str(d["index"]),"corpus":"lambada"} for d in docs]}
    save(dest/"meta.json",meta);key=bytes.fromhex(sha(dest/"meta.json"));begin=time.perf_counter()
    with (dest/"native.bin").open("wb") as f:
        f.write(WIRE.pack(b"R16A",n,v,key));f.writelines(raw for raw,z in rows)
    headers=[raw[:8] for raw,z in rows]
    words=[np.frombuffer(raw,dtype="<u2",offset=8,count=v) for raw,z in rows]
    stage={};a=hashlib.sha256()
    with (dest/"prefix.bin").open("wb") as f:
        def out(b):f.write(b);a.update(b)
        out(WIRE.pack(b"RBP1",n,v,key));out(b"".join(headers))
        for bits,step in zip(WIDTHS,UNIT_BITS):
            for w in words:out(pack_part((w>>(16-bits))&((1<<step)-1),step))
            stage[str(bits)]={"bytes":f.tell(),"sha256":a.hexdigest()}
        if v%2:out(bytes(2*n))
    native_seconds=time.perf_counter()-begin;begin=time.perf_counter()
    write_packet((z for raw,z in rows),"qeval",128,dest/"qeval.bin",qsrc)
    m={"meta":key.hex(),"native_sha256":sha(dest/"native.bin"),"prefix":stage,
       "qeval_sha256":sha(dest/"qeval.bin"),"n":n,"v":v}
    save(dest/"manifest.json",m)
    return {"native_emit_seconds":native_seconds,"qeval_seconds":time.perf_counter()-begin,"manifest_sha256":sha(dest/"manifest.json")}


def pack(args):
    import ucrt_log
    pre=read(HERE/"preflight.json");cap=read(args.work/"capture.json");docs=read(HERE/"inputs.json")["dataset"]["documents"];receipt={}
    audit=read(AUDIT/"native/fullword/normalizer/evidence/ucrt-expf.json")
    crt=ctypes.CDLL("ucrtbase.dll")
    crt._controlfp.argtypes=[ctypes.c_uint,ctypes.c_uint];crt._controlfp.restype=ctypes.c_uint
    log_machine=ucrt_log.capture()
    if log_machine!=read(AUDIT/"native/fullword/normalizer/ucrt-log-tables.json"):raise ValueError("Changed UCRT logarithm dispatch or tables")
    with compiled_writer(args.source,args.zig) as (cpp,build):
        if build["ucrtbase_sha256"]!=audit["ucrt_sha256"]:raise ValueError("UCRT differs from the audited elementary functions")
        for fam in ("danube","olmo"):
            name=fam+"-teacher"
            if name not in cap["models"] or name in cap["failures"]:continue
            names=sorted({n for k,t in pre["tasks"].items() if k.startswith(fam+"/") and not t["reasons"] for n in t["files"] if n not in cap["failures"]})
            begin=time.perf_counter();m=cap["models"][name];folder=args.work/fam/"capture"/(m["alias_of"] or name);rows=[]
            control=int(crt._controlfp(0,0));rounding=int(crt.fegetround())
            if control!=0x8001f or rounding!=0:raise ValueError("Producer floating environment differs from UCRT audit")
            for doc,h in zip(docs,m["array_sha256"]):
                f=folder/(str(doc["index"])+".npy");assert sha(f)==h
                z=np.load(f,allow_pickle=False)[0].copy();rows.append((cpp(z).tobytes(),z))
            assert len(rows)==96
            scopes={};sec=time.perf_counter()-begin
            escrow=args.work/fam/"escrow";escrow.mkdir(parents=True,exist_ok=True)
            for sid,i,j in frames():
                scopes[sid]=emit_scope(args.work/fam/"packets"/sid,names,docs[i:j],rows[i:j],args.qeval_source)
                dense=escrow/(sid+".npy");np.save(dense,np.stack([z for raw,z in rows[i:j]]))
                scopes[sid]["escrow_sha256"]=sha(dense)
            if int(crt._controlfp(0,0))!=control or int(crt.fegetround())!=rounding:raise ValueError("Changed producer floating environment")
            receipt[fam]={"cpp_rows_seconds":sec,"controlfp":hex(control),"fegetround":rounding,"scopes":scopes}
    save(args.work/"production.json",{"writer":dict(build,log_dispatch=log_machine["dispatch"]),"families":receipt})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("audit","capture","pack"))
    p.add_argument("--work",type=Path,default=WORK);p.add_argument("--dll",type=Path,default=BASE/"native-cache/bin")
    p.add_argument("--qeval-source",type=Path,default=BASE/"prospective-corpus/qeval-source.py")
    p.add_argument("--source",type=Path,default=BASE/"native-cache/upstream-perplexity.cpp")
    p.add_argument("--zig",type=Path,required=False);a=p.parse_args()
    if a.mode=="pack" and a.zig is None:p.error("--zig required for source-compiled writer")
    {"audit":audit,"capture":capture,"pack":pack}[a.mode](a)

