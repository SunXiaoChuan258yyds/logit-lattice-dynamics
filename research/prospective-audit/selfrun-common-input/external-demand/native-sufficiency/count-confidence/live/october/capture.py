"""Run the newly acquired, digest-locked GGUF once on the fixed token chunk."""
import ctypes as ct
import json
from pathlib import Path
import sys
from time import perf_counter

from fetch import HERE, RAW, HASH, REV, SIZE, WEIGHT, digest

CROSS=HERE.parents[3]/"cross-evaluator"
sys.path.insert(0,str(CROSS))
from forward import Batch, Model, Runtime, ROOT, load_frame, np


def main():
    record=HERE/"forward.json"
    dest=RAW/"147.npy"
    if record.exists():
        old=json.loads(record.read_bytes())
        assert digest(dest)==old["arrays"][0]["sha256"]
        print("Sealed forward already exists.")
        return
    if dest.exists() or dest.with_suffix(".tmp.npy").exists():
        raise RuntimeError("Uncommitted candidate output exists. Inspect before repeating any forward.")
    assert WEIGHT.stat().st_size==SIZE and digest(WEIGHT)==HASH
    # The complete header is a token table. load_frame verifies its digest and opens no teacher value rows.
    manifest,tokens=load_frame()
    assert manifest["entire_chunk"]==147 and manifest["context"]==768
    ids=np.array(tokens[147],dtype="<i4",order="C")
    positions=list(range(384,767))
    bdir=ROOT.parent/"native-cache/bin"
    expectation=json.loads((CROSS/"forwards/unsloth.json").read_bytes())
    assert digest(bdir/"llama.dll")==expectation["dll_sha256"]
    runtime=Runtime(bdir)
    t=perf_counter()
    model=Model(runtime,WEIGHT,threads=4,embeddings=False,context_size=768,gpu_layers=0)
    open_s=perf_counter()-t
    try:
        assert model.v==248320
        def vocab(s,typ):
            f=getattr(runtime.dll,"llama_vocab_"+s)
            f.argtypes,f.restype=[ct.c_void_p],typ
            return f(model.vocab)
        bos,add_bos,add_eos=vocab("bos",ct.c_int32),vocab("get_add_bos",ct.c_bool),vocab("get_add_eos",ct.c_bool)
        assert not add_eos
        if add_bos:
            ids[0]=bos
        mask=np.zeros(len(ids),dtype=np.int8)
        mask[positions]=1
        batch=Batch(len(ids),ids.ctypes.data,None,None,None,None,mask.ctypes.data)
        runtime.memory_clear(runtime.get_memory(model.context),True)
        t=perf_counter()
        if runtime.decode(model.context,batch):
            raise RuntimeError("Single October GGUF decode failed")
        seconds=perf_counter()-t
        temp=dest.with_suffix(".tmp.npy")
        arr=np.lib.format.open_memmap(temp,mode="w+",dtype="<f4",shape=(383,model.v))
        for k,j in enumerate(positions):
            z=runtime.get_logits_ith(model.context,j)
            if not z:
                raise ValueError("Missing requested output position")
            arr[k]=np.ctypeslib.as_array(z,shape=(model.v,))
            if not np.isfinite(arr[k]).all():
                raise ValueError("Candidate logits not finite")
        arr.flush()
        del arr
        array_sha=digest(temp)
        temp.replace(dest)
    finally:
        model.close()
    out=dict(model="october-bartowski",revision=REV,weight_sha256=HASH,weight_bytes=SIZE,
             dll_sha256=digest(bdir/"llama.dll"),backend="llama.cpp b13032 Windows x64 CPU",context=768,
             cpu_threads=4,gpu_layers=0,decode_calls=1,opened_seconds=open_s,decode_seconds=seconds,
             original_token_table_sha256=manifest["header_sha256"],bos=bos,add_bos=add_bos,add_eos=add_eos,
             arrays=[dict(chunk=147,positions=positions,shape=[383,248320],file=dest.name,sha256=array_sha)])
    record.write_bytes((json.dumps(out,indent=2)+"\n").encode())
    print(seconds,array_sha,flush=True)


if __name__=="__main__":
    main()
