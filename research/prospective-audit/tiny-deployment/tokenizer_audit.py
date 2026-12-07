"""Verify native tokenizer compatibility from real GGUF headers without any forward pass."""
import argparse
import hashlib
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
from capture import BASE,HERE,Model,Runtime,audit_weights,digest_file,read,save


def prefixes(runtime,path,texts):
    opt=runtime.model_default_params(); opt.vocab_only=True; opt.n_gpu_layers=0
    handle=runtime.model_load_from_file(os.fsencode(path.resolve()),opt)
    if not handle: raise RuntimeError("Failed to open vocabulary "+str(path))
    try:
        vocab=runtime.model_get_vocab(handle)
        helper=SimpleNamespace(api=runtime,vocab=vocab)
        return np.asarray([Model.tokens(helper,text)[:128] for text in texts],dtype="<i4")
    finally:
        runtime.model_free(handle)


def text_list(manifest,parquet):
    if digest_file(parquet)!=manifest["source_corpus_sha256"]:raise ValueError("Corpus digest differs")
    docs={d["id"]:d["text_sha256"] for d in manifest["documents"]}
    texts={}
    for batch in pq.ParquetFile(parquet).iter_batches(columns=["id","text"],batch_size=2048):
        for r in batch.to_pylist():
            key=str(r["id"])
            if key in docs:
                if hashlib.sha256(r["text"].encode()).hexdigest()!=docs[key]:raise ValueError(key)
                texts[key]=r["text"]
    return [texts[key] for key in docs]


def header(path):
    with path.open("rb") as f:
        def number(fmt):return struct.unpack("<"+fmt,f.read(struct.calcsize("<"+fmt)))[0]
        def skip(kind):
            if kind==8:
                f.seek(number("Q"),1)
            elif kind==9:
                sub,n=number("I"),number("Q")
                if sub in audit_weights.SCALAR:f.seek(n*struct.calcsize("<"+audit_weights.SCALAR[sub]),1)
                else:
                    for _ in range(n):skip(sub)
            else:
                number(audit_weights.SCALAR[kind])
        if f.read(4)!=b"GGUF" or number("I")!=3:raise ValueError("Expected GGUF v3")
        f.seek(16);m=number("Q")
        for _ in range(m):
            skip(8);skip(number("I"))
        length=f.tell();f.seek(0);src=f.read(length)
    return src


def run(work,parquet,dll):
    manifest=read(HERE/"inputs.json");texts=text_list(manifest,parquet)
    runtime=Runtime(dll);allseq={};headers={}
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        for item in manifest["catalog"]:
            if item["role"] not in {"candidate","reference"}:continue
            name=item["id"];path=work/"weights"/(name+".gguf")
            if not path.exists():path=path.with_suffix(".part")
            src=header(path);headers[name]=hashlib.sha256(src).hexdigest()
            # Replace the tensor count with zero and retain all original metadata bytes.
            copy=Path(tmp)/(name+".gguf")
            copy.write_bytes(src[:8]+bytes(8)+src[16:]+bytes((-len(src))%32))
            allseq[name]=prefixes(runtime,copy,texts)
    if any(x.shape!=(96,128) for x in allseq.values()):raise ValueError("Short registered input")
    t=allseq["teacher"]
    return {"inputs_sha256":digest_file(HERE/"inputs.json"),"dll_sha256":digest_file(dll/"llama.dll"),
            "documents":96,"prefix_length":128,"metadata_sha256":headers,
            "native_prefix_sha256":{k:hashlib.sha256(x.tobytes()).hexdigest() for k,x in allseq.items()},
            "matches_reference_by_panel":{k:np.all(x==t,axis=1).reshape(8,12).sum(axis=1).tolist() for k,x in allseq.items()},
            "first_different_position":{k:[int(np.flatnonzero(row!=ref)[0]) if np.any(row!=ref) else None
                                          for row,ref in zip(x,t)] for k,x in allseq.items()}}
    

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=BASE/"tiny-deployment")
    p.add_argument("--dll",type=Path,default=BASE/"native-cache/bin")
    p.add_argument("--parquet",type=Path,default=BASE/"prospective-corpus/simple.parquet")
    p.add_argument("--output",type=Path,default=HERE/"tokenizer-preflight.json")
    a=p.parse_args();save(a.output,run(a.work,a.parquet,a.dll))

