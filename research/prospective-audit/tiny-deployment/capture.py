"""Audit source GGUFs, run each unique model once per input, and write teacher-only packets."""
import argparse
import ctypes
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE=Path(__file__).resolve().parent
AUDIT=HERE.parent
REPO=AUDIT.parents[1]
BASE=REPO.parent
sys.path[:0]=[str(AUDIT/"assets"),str(AUDIT/"native"),str(AUDIT),str(REPO/"experiments")]
import audit_weights
from rank_native_api import Model, Runtime
from rank_native_gguf import digest_file
from panel_writer import write as native_write
from panel_io import peak_bytes
from released_readers import write_packet

POS=(64,80,96,112)
V=32000


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes((json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())


def folders(work):
    return [work/f"panel-{i:02d}" for i in range(1,9)]


def architecture(meta):
    keys=("context_length","embedding_length","block_count","feed_forward_length","attention.head_count",
          "attention.head_count_kv","attention.layer_norm_rms_epsilon","rope.dimension_count")
    return {k:meta["llama."+k] for k in keys if "llama."+k in meta}


def audit(args):
    import pyarrow.parquet as pq
    manifest=read(HERE/"inputs.json")
    assert digest_file(args.parquet)==manifest["source_corpus_sha256"]
    need={d["id"]:d["text_sha256"] for d in manifest["documents"]}
    texts={}
    for batch in pq.ParquetFile(args.parquet).iter_batches(columns=["id","text"],batch_size=1024):
        for item in batch.to_pylist():
            doc=str(item["id"])
            if doc in need:
                assert hashlib.sha256(item["text"].encode()).hexdigest()==need[doc]
                texts[doc]=item["text"]
    assert len(texts)==96
    runtime=Runtime(args.dll)
    ggml=ctypes.CDLL(str(args.dll/"ggml-base.dll"))
    ggml.ggml_type_size.argtypes=[ctypes.c_int];ggml.ggml_type_size.restype=ctypes.c_size_t
    ggml.ggml_blck_size.argtypes=[ctypes.c_int];ggml.ggml_blck_size.restype=ctypes.c_int64
    for typ in (0,1,10,11,12,13,14,18,21,22):
        audit_weights.BLOCK[typ]=(ggml.ggml_blck_size(typ),ggml.ggml_type_size(typ))
    records={}
    canonical=None
    signatures={}
    tokenizer=None
    schema=None
    probe=read(HERE/"tokenizer-preflight.json")
    full_prefixes={}
    for item in sorted((x for x in manifest["catalog"] if x["role"] in ("candidate","reference")),
                       key=lambda x:(x["role"]!="reference",x["id"])):
        name=item["id"]; path=args.work/"weights"/(name+".gguf")
        assert path.stat().st_size==item["bytes"] and digest_file(path)==item["sha256"]
        sig,tbl,meta=audit_weights.inspect(path)
        assert meta["general.architecture"]=="llama"
        tensor_schema={k:t["shape"] for k,t in tbl.items()}
        if schema is None: schema=tensor_schema
        assert schema==tensor_schema
        keys=("tokenizer.ggml.model","tokenizer.ggml.tokens","tokenizer.ggml.scores","tokenizer.ggml.token_type",
              "tokenizer.ggml.bos_token_id","tokenizer.ggml.eos_token_id")
        tok={k:audit_weights.h(audit_weights.canonical(meta[k])) for k in keys}
        if tokenizer is None: tokenizer=tok
        shared=("tokenizer.ggml.model","tokenizer.ggml.tokens","tokenizer.ggml.bos_token_id","tokenizer.ggml.eos_token_id")
        assert all(tok[k]==tokenizer[k] for k in shared) and len(meta["tokenizer.ggml.tokens"])==V
        opt=runtime.model_default_params();opt.vocab_only=True;opt.n_gpu_layers=0
        handle=runtime.model_load_from_file(os.fsencode(path.resolve()),opt)
        assert handle
        try:
            vocab=runtime.model_get_vocab(handle);assert runtime.vocab_n_tokens(vocab)==V
            helper=SimpleNamespace(api=runtime,vocab=vocab)
            seqs=np.asarray([Model.tokens(helper,texts[d["id"]])[:128] for d in manifest["documents"]],dtype="<i4")
            assert seqs.shape==(96,128)
            full_prefixes[name]=seqs
            assert hashlib.sha256(seqs.tobytes()).hexdigest()==probe["native_prefix_sha256"][name]
            if name.startswith("imatrix-"):
                if canonical is None: canonical=seqs.copy()
                assert np.array_equal(seqs,canonical)
        finally:
            runtime.model_free(handle)
        alias=signatures.get(sig)
        signatures.setdefault(sig,name)
        records[name]={"gguf":item["sha256"],"tensor_signature":sig,"tensor_count":len(tbl),
                       "tensor_types":dict(Counter(t["dtype"] for t in tbl.values())),
                       "architecture":architecture(meta),"tokenizer":tok,"alias_of":alias,
                       "general_file_type":meta.get("general.file_type"),"general_name":meta.get("general.name")}
    common=set.intersection(*(set(r["architecture"]) for r in records.values()))
    assert all(len({r["architecture"][k] for r in records.values()})==1 for k in common)
    assert canonical is not None and np.array_equal(full_prefixes["teacher"],full_prefixes["ollama-q3-k-s"])
    assert np.all(np.any(canonical!=full_prefixes["teacher"],axis=1))
    np.save(args.work/"tokens.npy",canonical)
    names=sorted(n for n,r in records.items() if n.startswith("imatrix-") and r["alias_of"] is None)
    assert len(names)>=3
    receipt={"inputs_sha256":digest_file(HERE/"inputs.json"),"records":records,"names":names,
             "tokens_sha256":digest_file(args.work/"tokens.npy"),"dll_sha256":digest_file(args.dll/"llama.dll"),
             "prefixes":[hashlib.sha256(row.tobytes()).hexdigest() for row in canonical],
             "amendment_sha256":digest_file(HERE/"AMENDMENT.md"),"original_gate":"failed: 0/96 cross-channel matches",
             "excluded_native_candidate":"ollama-q3-k-s","tokenizer_preflight_sha256":digest_file(HERE/"tokenizer-preflight.json")}
    save(HERE/"preflight.json",receipt)
    print("Audited",len(records),"GGUFs;",len(names),"distinct candidates",flush=True)


def capture(args):
    pre=read(HERE/"preflight.json"); manifest=read(HERE/"inputs.json")
    assert digest_file(HERE/"inputs.json")==pre["inputs_sha256"] and digest_file(args.dll/"llama.dll")==pre["dll_sha256"]
    assert digest_file(args.work/"tokens.npy")==pre["tokens_sha256"] and digest_file(HERE/"AMENDMENT.md")==pre["amendment_sha256"]
    tokens=np.load(args.work/"tokens.npy",allow_pickle=False)
    panels=folders(args.work)
    for i,panel in enumerate(panels):
        docs=manifest["documents"][12*i:12*i+12]
        rows=[dict(corpus="simplewiki",id=d["id"],position=p) for d in docs for p in POS]
        save(panel/"meta.json",dict(family="tinyllama-1.1b-chat-v1.0",names=pre["names"],valid=V,rows=rows))
    runtime=Runtime(args.dll); times={}
    for n in ["teacher",*pre["names"]]:
        weight=args.work/"weights"/(n+".gguf")
        assert digest_file(weight)==pre["records"][n]["gguf"]
        receipt=args.work/(n+"-capture.json")
        if receipt.exists():
            old=read(receipt)
            assert old["gguf"]==pre["records"][n]["gguf"] and old["preflight_sha256"]==digest_file(HERE/"preflight.json")
            assert all(digest_file(p/(n+".npy"))==h for p,h in zip(panels,old["arrays"]))
            times[n]=old
            continue
        journal=args.work/"forward-attempts.jsonl"
        total=len(journal.read_text().splitlines()) if journal.exists() else 0
        start=time.perf_counter()
        model=Model(runtime,weight,threads=4,context_size=128,embeddings=False)
        try:
            for j,p in enumerate(panels):
                done=p/(n+".done.json")
                if done.exists():
                    stamp=read(done)
                    assert stamp["preflight_sha256"]==digest_file(HERE/"preflight.json") and stamp["array_sha256"]==digest_file(p/(n+".npy"))
                    continue
                rows=[];panel_start=time.perf_counter()
                for d,seq in enumerate(tokens[12*j:12*j+12]):
                    if total>=7*96: raise RuntimeError("Registered forward limit reached")
                    with journal.open("a",encoding="ascii") as log:
                        log.write(json.dumps([n,12*j+d])+"\n")
                    total+=1
                    rows.append(model.decode(seq,[v+1 for v in POS])[0])
                z=np.concatenate(rows)
                if z.dtype!=np.float32 or z.shape!=(48,V) or not np.isfinite(z).all():raise ValueError(n)
                np.save(p/(n+".npy"),z)
                save(done,{"preflight_sha256":digest_file(HERE/"preflight.json"),"array_sha256":digest_file(p/(n+".npy")),
                           "seconds":time.perf_counter()-panel_start})
        finally:model.close()
        rec={"gguf":pre["records"][n]["gguf"],"preflight_sha256":digest_file(HERE/"preflight.json"),
             "seconds":time.perf_counter()-start,"calls":96,"tokens":12288,
             "arrays":[digest_file(p/(n+".npy")) for p in panels]}
        times[n]=rec; save(receipt,rec)
        print(n,rec["seconds"],"seconds",flush=True)
    save(args.work/"capture-times.json",{"models":times,"process_peak_bytes":peak_bytes()})


def pack(args):
    out={}
    for panel in folders(args.work):
        s=time.perf_counter()
        native_write(panel/"meta.json",panel/"teacher.npy",V,panel/"native")
        native_sec=time.perf_counter()-s
        s=time.perf_counter()
        write_packet(np.load(panel/"teacher.npy",mmap_mode="r"),"qeval",128,panel/"qeval.bin",args.qeval_source)
        out[panel.name]={"native_seconds":native_sec,"qeval_seconds":time.perf_counter()-s,
                         "qeval_sha256":digest_file(panel/"qeval.bin"),"native_manifest_sha256":digest_file(panel/"native/packet-manifest.json")}
    save(args.work/"packet-production.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("audit","capture","pack"))
    p.add_argument("--work",type=Path,default=BASE/"tiny-deployment")
    p.add_argument("--dll",type=Path,default=BASE/"native-cache/bin")
    p.add_argument("--parquet",type=Path,default=BASE/"prospective-corpus/simple.parquet")
    p.add_argument("--qeval-source",type=Path,default=BASE/"prospective-corpus/qeval-source.py")
    a=p.parse_args()
    {"audit":audit,"capture":capture,"pack":pack}[a.stage](a)
