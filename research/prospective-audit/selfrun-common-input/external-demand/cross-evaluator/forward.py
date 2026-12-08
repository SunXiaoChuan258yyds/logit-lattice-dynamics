"""Independent Windows CPU candidate forwards on the archived public token sequences."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from acquire import HERE, RAW, ROOT, load, save
from encode import load_frame

sys.path.insert(0, str(ROOT/"experiments"))
from rank_native_api import Batch, Model, Runtime


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda:src.read(4<<20),b""):
            h.update(block)
    return h.hexdigest()


def run(name):
    m, token_table = load_frame()
    obj=load(HERE/"objects.json")["objects"][name]
    path=RAW/"weights"/(obj["sha256"]+".gguf")
    if not path.exists() or path.stat().st_size!=obj["size"] or file_sha(path)!=obj["sha256"]:
        raise ValueError(f"Missing verified {name} weight")
    bdir=ROOT.parent/"native-cache/bin"
    receipt=HERE/"forwards"/(name+".json")
    runtime=Runtime(bdir)
    start=perf_counter()
    model=Model(runtime,path,threads=4,embeddings=False,context_size=m["context"],gpu_layers=0)
    open_s=perf_counter()-start
    if model.v!=m["vocabulary"]:
        raise ValueError("Different vocabulary")
    def vocab_fn(s,typ):
        f=getattr(runtime.dll,"llama_vocab_"+s)
        f.argtypes,f.restype=[C.c_void_p],typ
        return f(model.vocab)
    bos=vocab_fn("bos",C.c_int32)
    add_bos=vocab_fn("get_add_bos",C.c_bool)
    add_eos=vocab_fn("get_add_eos",C.c_bool)
    if add_eos:
        raise ValueError("The native source requires an evaluation vocabulary without added EOS")
    info=[]
    wall=[]
    try:
        for c in m["chunks"]:
            jj=list(range(m["context"]//2,m["context"]-1)) if c==m["entire_chunk"] else m["sample"][str(c)]
            ids=np.array(token_table[c],dtype=np.int32,order="C")
            if add_bos:
                ids[0]=bos
            out=RAW/"candidate-rows"/name/f"{c}.npy"
            out.parent.mkdir(exist_ok=True,parents=True)
            mask=np.zeros(len(ids),dtype=np.int8)
            mask[jj]=1
            batch=Batch(len(ids),ids.ctypes.data,None,None,None,None,mask.ctypes.data)
            t0=perf_counter()
            runtime.memory_clear(runtime.get_memory(model.context), True)
            if runtime.decode(model.context,batch):
                raise RuntimeError(f"Candidate decode failed on {name} chunk {c}")
            wall.append(dict(chunk=c,seconds=perf_counter()-t0))
            tmp=out.with_suffix(".tmp.npy")
            arr=np.lib.format.open_memmap(tmp,mode="w+",dtype="<f4",shape=(len(jj),model.v))
            for k,j in enumerate(jj):
                z=runtime.get_logits_ith(model.context,j)
                if not z:
                    raise RuntimeError(f"No output for {c}, {j}")
                arr[k]=np.ctypeslib.as_array(z,shape=(model.v,))
                if not np.isfinite(arr[k]).all():
                    raise ValueError("Non-finite logits")
            arr.flush()
            del arr
            digest=file_sha(tmp)
            if out.exists() and file_sha(out)!=digest:
                raise ValueError("Independent forward bytes differ, both results retained")
            os.replace(tmp,out)
            info.append(dict(chunk=c,positions=jj,shape=[len(jj),model.v],file=out.name,sha256=digest))
            print(name,c,len(jj),f"{wall[-1]['seconds']:.2f}s",flush=True)
    finally:
        model.close()
    save(receipt,dict(model=name,weight=obj,dll_sha256=file_sha(bdir/"llama.dll"),backend="llama.cpp b13032 Windows CPU", 
        native_cpu_threads=4,context=m["context"],add_bos=add_bos,add_eos=add_eos,bos=bos,arrays=info))
    output=RAW/"timings"/(name+".json")
    if not output.exists():
        save(output,dict(open_s=open_s,decode=wall))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    run(p.parse_args().name)
