"""Identify the checkpoint and hash numerical active weights, independent of GGUF packaging."""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import os
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"assets"))
import audit_weights

class Traits(C.Structure):
    _fields_=[("name",C.c_char_p),("block",C.c_int64),("interleave",C.c_int64),
              ("size",C.c_size_t),("quantized",C.c_bool),("decode",C.c_void_p),("encode",C.c_void_p)]

def file_sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20),b""):h.update(chunk)
    return h.hexdigest()

def core_hash(family,table):
    active={k:v for k,v in table.items() if not (family=="qwen" and k.startswith("blk.24."))}
    if "output.weight" in active and active["output.weight"]==active.get("token_embd.weight"):
        del active["output.weight"]
    return audit_weights.h(audit_weights.canonical(active))

def fingerprint(family,path,expected,dll):
    if file_sha(path)!=expected:raise ValueError("Wrong complete GGUF SHA-256")
    if file_sha(dll)!="4bcf3a1870432aba5b2f40c9f159b038eb605eefd7aede48e3a37dfe0a88f595":
        raise ValueError("Expected the pinned b13032 ggml-base.dll")
    dll=dll.resolve();handle=os.add_dll_directory(str(dll.parent));lib=C.CDLL(str(dll))
    lib.ggml_get_type_traits.argtypes=[C.c_int];lib.ggml_get_type_traits.restype=C.POINTER(Traits)
    class Sizes(dict):
        def __missing__(self,k):
            t=lib.ggml_get_type_traits(k).contents
            if not t.block or not t.size:raise ValueError("Unsupported GGML codec")
            self[k]=(t.block,t.size);return self[k]
    audit_weights.BLOCK=Sizes(audit_weights.BLOCK)
    raw_sig,tensors,m=audit_weights.inspect(path)
    pred=json.loads((HERE.parent/"chronological-release/predictions.json").read_bytes())["capture"]
    refs=[v for n,v in pred.items() if n.startswith(family+"-")]
    ref=refs[0];valid=ref["vocab"];vocab=m.get("tokenizer.ggml.tokens",[])[:valid]
    arch=m.get("general.architecture");ok=(arch=="qwen35" and m.get("qwen35.embedding_length")==1024
        and m.get("qwen35.block_count") in (24,25)) if family=="qwen" else (arch=="gpt2" and
        m.get("gpt2.embedding_length")==768 and m.get("gpt2.block_count")==12)
    ok=ok and audit_weights.h(audit_weights.canonical(vocab))==ref["vocabulary_order_sha256"]
    for k in ref["checkpoint_anchors"]:
        ok=ok and tensors.get(k,{}).get("sha256") in {r["checkpoint_anchors"][k]["observed"] for r in refs}
    out=dict(family=family,file_sha256=expected,bytes=path.stat().st_size,full_named_bytes_sha256=raw_sig,
             file_type=m.get("general.file_type"),decoder_dll_sha256=file_sha(dll))
    if not ok:return dict(out,status="incompatible",reason="geometry, ordered vocabulary or checkpoint anchor mismatch")
    operator=C.CFUNCTYPE(None,C.c_void_p,C.c_void_p,C.c_int64);table={}
    with path.open("rb") as f:
        for k,t in sorted(tensors.items()):
            if family=="qwen" and k.startswith("blk.24."):continue
            kind=t["dtype"];traits=lib.ggml_get_type_traits(kind).contents
            transform=operator(traits.decode) if traits.decode else None
            f.seek(t["offset"]);left=t["bytes"];h=hashlib.sha256()
            while left:
                count=min(left,traits.size*max(1,262144//traits.block))
                data=f.read(count);left-=count
                if len(data)!=count or count%traits.size:raise ValueError("Truncated tensor")
                if kind==0:z=np.frombuffer(data,dtype="<f4").copy()
                else:
                    if transform is None:raise ValueError(f"No FP32 decoder for GGML type {kind}")
                    z=np.empty(count//traits.size*traits.block,dtype="<f4")
                    transform(C.c_char_p(data),z.ctypes.data,z.size)
                if not np.isfinite(z).all():raise ValueError("Nonfinite decoded weight")
                z[z==0]=0
                h.update(z.tobytes())
            table[k]={"shape":t["shape"],"fp32_sha256":h.hexdigest()}
    return dict(out,status="compatible",active_tensor_count=len(table),signature=core_hash(family,table))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("family",choices=["qwen","gpt2"]);p.add_argument("file",type=Path)
    p.add_argument("sha256");p.add_argument("--ggml-base",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();receipt=fingerprint(a.family,a.file,a.sha256,a.ggml_base)
    with a.out.open("x",encoding="utf-8") as f:json.dump(receipt,f,indent=2,sort_keys=True);f.write("\n")
