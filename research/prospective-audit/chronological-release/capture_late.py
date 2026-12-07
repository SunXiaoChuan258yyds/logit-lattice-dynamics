"""Check the model/vocabulary objects, then reproduce the registered causal prefixes on CPU."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from archive import DLL,FILES,HERE,OLD,WORK,read,save,sha
import audit_weights
from rank_native_api import Runtime,Model

TOK={"qwen":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
     "gpt2":"8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"}


def lexical(fam):
    f=WORK/"tokenizers"/(fam+".json")
    assert sha(f)==TOK[fam]
    j=read(f);v=dict(j["model"]["vocab"])
    for x in j.get("added_tokens",[]):
        assert v.get(x["content"],x["id"])==x["id"]
        v[x["content"]]=x["id"]
    assert sorted(v.values())==list(range(len(v)))
    return [k for k,i in sorted(v.items(),key=lambda item:item[1])]


def inputs(fam):
    reg=read(HERE/"rows.json")
    if fam=="gpt2":
        r=reg["gpt2"]
        return [("onnx",r["tokens"],r["positions0"])]
    f=OLD/"metadata/corpus/all-cases.json"
    assert sha(f)==reg["qwen_casefile_sha256"]
    docs={d["id"]:d["token_ids"] for d in read(f)["cases"]};out=[]
    for r in reg["qwen"]:
        ids=docs[r["case"]]
        assert hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()==r["token_ids_sha256"]
        out.append((r["case"],ids,r["positions0"]))
    return out


class QuantSizes(dict):
    def __missing__(self,key):
        lib=ctypes.CDLL(str(DLL/"ggml-base.dll"))
        lib.ggml_blck_size.argtypes=[ctypes.c_int];lib.ggml_blck_size.restype=ctypes.c_int64
        lib.ggml_type_size.argtypes=[ctypes.c_int];lib.ggml_type_size.restype=ctypes.c_size_t
        size=(lib.ggml_blck_size(key),lib.ggml_type_size(key))
        assert 0<min(size)<=max(size)<32768
        self[key]=size
        return size


def execute(fam,name,metadata_only=False):
    alias=fam+"-"+name
    out=WORK/"capture"/alias;out.mkdir(parents=True,exist_ok=True)
    now=time.perf_counter()
    model_path=WORK/"weights"/(alias+".gguf")
    item=read(HERE/"sources.json")["candidates"][fam][name]
    assert model_path.stat().st_size==item["bytes"] and sha(model_path)==item["sha256"]
    rt=Runtime(DLL)
    audit_weights.BLOCK=QuantSizes(audit_weights.BLOCK)
    sig,tensors,meta=audit_weights.inspect(model_path)
    tokens=meta["tokenizer.ggml.tokens"];vocab=lexical(fam)
    bad=[i for i,(x,y) in enumerate(zip(vocab,tokens)) if x!=y]
    arch=meta["general.architecture"]
    rec=dict(alias=alias,file_sha256=item["sha256"],named_tensors_sha256=sig,
        full_named_tensor_count=len(tensors),vocabulary=len(tokens),valid=len(vocab),arch=arch,
        catalogue_token_sha256=audit_weights.h(audit_weights.canonical(tokens[:len(vocab)])),
        official_token_sha256=audit_weights.h(audit_weights.canonical(vocab)),vocab_differences=len(bad),
        first_token_differences=[[i,tokens[i],vocab[i]] for i in bad[:10]],
        geometry={k:v for k,v in meta.items() if k.startswith(arch+".")},runtime_sha256=sha(DLL/"llama.dll"))
    if fam=="qwen":
        refs=read(HERE.parents[2]/"results/market/source-identities.json")["official_reference_anchors"]
        wanted=next(x for x in refs if x["repo"]=="Qwen/Qwen3.5-0.8B")
        anchors={r["gguf_name"]:r["f32_plus_one_sha256"] for r in wanted["anchors"]}
    else:
        wanted=read(WORK/"tokenizers/gpt2-anchors.json")
        anchors={r["gguf_name"]:r["sha256"] for r in wanted["anchors"]}
    rec["checkpoint_anchors"]={k:dict(expected=v,observed=tensors.get(k,{}).get("sha256")) for k,v in anchors.items()}
    for k,x in rec["checkpoint_anchors"].items():
        x["same_source_conversion"]="exact" if x["expected"]==x["observed"] else None
        if fam=="gpt2" and x["same_source_conversion"] is None:
            original=WORK/("tokenizers/gpt2-"+k+".bin")
            assert sha(original)==x["expected"]
            half=np.fromfile(original,dtype="<f4").astype("<f2").astype("<f4")
            x["f32_via_f16_sha256"]=hashlib.sha256(half.tobytes()).hexdigest()
            if x["f32_via_f16_sha256"]==x["observed"]:
                x["same_source_conversion"]="FP32 rounded to IEEE FP16 then written as FP32"
    save(out/"tensor-hashes.json",tensors);save(out/"preflight.json",rec)
    if any(x["same_source_conversion"] is None for x in rec["checkpoint_anchors"].values()):
        raise ValueError("Checkpoint normalization anchors do not match the released source")
    if bad or len(tokens)<len(vocab):raise ValueError("Valid token vocabulary differs")
    if fam=="gpt2" and (arch!="gpt2" or meta["gpt2.embedding_length"]!=768 or meta["gpt2.block_count"]!=12):
        raise ValueError("Model is not the GPT-2 124M geometry")
    if fam=="qwen" and (not arch.startswith("qwen35") or meta[arch+".embedding_length"]!=1024):
        raise ValueError("Model is not the Qwen3.5-0.8B geometry")
    rows=inputs(fam);context=max(len(ids) for _,ids,_ in rows)
    rec.update(preflight_seconds=time.perf_counter()-now)
    save(out/"preflight.json",rec)
    if metadata_only:return
    start=time.perf_counter();model=Model(rt,model_path,threads=4,context_size=context,embeddings=False)
    docs=[]
    try:
        assert model.v==len(tokens)
        for n,ids,p in rows:
            f=out/(n+".npy");mark=out/(n+".receipt.json")
            if mark.exists():
                doc=read(mark);assert doc["file_sha256"]==item["sha256"] and doc["sha256"]==sha(f)
            else:
                tick=time.perf_counter()
                with (out/"journal.jsonl").open("a",encoding="utf-8") as j:
                    j.write(json.dumps(dict(case=n,started_unix=time.time(),file_sha256=item["sha256"]))+"\n")
                z,_=model.decode(ids,[i+1 for i in p])
                assert z.shape==(len(p),model.v) and z.dtype.str=="<f4" and np.isfinite(z).all()
                tmp=f.with_suffix(".part")
                with tmp.open("wb") as stream:np.save(stream,z[:,:len(vocab)],allow_pickle=False)
                os.replace(tmp,f)
                doc=dict(case=n,file_sha256=item["sha256"],sha256=sha(f),bytes=f.stat().st_size,
                    seconds=time.perf_counter()-tick,n_tokens=len(ids),n_positions=len(p))
                save(mark,doc)
            docs.append(doc);print(alias,n,flush=True)
    finally:
        model.close()
    save(out/"complete.json",dict(documents=docs,seconds=time.perf_counter()-start,preflight=sha(out/"preflight.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("family",choices=FILES);p.add_argument("name")
    p.add_argument("--metadata-only",action="store_true");a=p.parse_args()
    assert a.name in FILES[a.family]
    execute(a.family,a.name,a.metadata_only)
