"""Run the registered CPU model on each untouched token window, using the presealed output masks."""
import ctypes as C
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter,process_time

from plan import HERE,RAW,ROOT,CROSS,DEPOT,OCT,NAMES,V,read,freeze,file_hash
sys.path.insert(0,str(CROSS))
from forward import Batch,Model,Runtime,load_frame,np

def git_checked(path,commit):
    spec=commit+":"+path.relative_to(ROOT).as_posix()
    return subprocess.check_output(["git","show",spec],cwd=ROOT)==path.read_bytes()

def run(name):
    plan=read(HERE/"draw.json")
    assert git_checked(HERE/"sealed.json","d59a753")
    assert git_checked(HERE/"public-panel.json","d59a753")
    for c in plan["blocks"]:
        assert git_checked(HERE/"messages"/f"{c}.qcert","d59a753")
    obj=plan["weights"][name]
    candidate=(DEPOT/"weights"/(obj["sha256"]+".gguf") if name in NAMES[:6] else
               OCT/"raw/october-bartowski.gguf" if name=="oct-bartowski" else RAW/"i1.gguf")
    assert candidate.stat().st_size==obj["size"] and file_hash(candidate)==obj["sha256"]
    manifest,tokens=load_frame()
    js={c:plan["frames"][str(c)]["positions"] for c in plan["blocks"]}
    if name=="i1":js[147]=list(range(384,416))
    out=RAW/"candidates"/name;out.mkdir(parents=True,exist_ok=True)
    receipts=HERE/"forwards";receipts.mkdir(exist_ok=True)
    dest=receipts/(name+".json")
    if dest.exists():
        held=read(dest)
        assert all(file_hash(out/r["file"])==r["sha256"] for r in held["arrays"])
        return
    bdir=ROOT.parent/"native-cache/bin"
    dll=file_hash(bdir/"llama.dll")
    assert dll==read(CROSS/"forwards/unsloth.json")["dll_sha256"]
    runtime=Runtime(bdir)
    t0=perf_counter();p0=process_time()
    model=Model(runtime,candidate,threads=4,embeddings=False,context_size=768,gpu_layers=0)
    opened=perf_counter()-t0;opened_cpu=process_time()-p0
    try:
        def vocab(key,typ):
            f=getattr(runtime.dll,"llama_vocab_"+key)
            f.argtypes,f.restype=[C.c_void_p],typ
            return f(model.vocab)
        bos,add_bos,add_eos=vocab("bos",C.c_int32),vocab("get_add_bos",C.c_bool),vocab("get_add_eos",C.c_bool)
        assert not add_eos and model.v==V
        result=[]
        for c,positions in js.items():
            target=out/f"{c}.npy";ck=out/f"{c}.json";tmp=out/f"{c}.tmp.npy"
            if ck.exists():
                old=read(ck)
                assert file_hash(target)==old["sha256"] and old["positions"]==positions
                result.append(old);continue
            if tmp.exists() or target.exists():
                raise ValueError("Unreceipted forward found. Inspect before any retry.")
            ids=np.array(tokens[c],dtype="<i4",order="C",copy=True)
            if add_bos:ids[0]=bos
            mask=np.zeros(768,dtype=np.int8);mask[positions]=1
            batch=Batch(768,ids.ctypes.data,None,None,None,None,mask.ctypes.data)
            runtime.memory_clear(runtime.get_memory(model.context),True)
            t=perf_counter();p=process_time()
            if runtime.decode(model.context,batch):
                raise RuntimeError(f"Native decode failed for {name} block {c}")
            wall,cpu=perf_counter()-t,process_time()-p
            arr=np.lib.format.open_memmap(tmp,mode="w+",dtype="<f4",shape=(len(positions),V))
            for i,j in enumerate(positions):
                logits=runtime.get_logits_ith(model.context,j)
                if not logits:raise ValueError("Missing registered logit vector")
                arr[i]=np.ctypeslib.as_array(logits,shape=(V,))
                if not np.isfinite(arr[i]).all():raise ValueError("Nonfinite logits")
            arr.flush();del arr
            signature=file_hash(tmp);tmp.replace(target)
            row=dict(chunk=c,positions=positions,shape=[len(positions),V],file=target.name,
                     bytes=target.stat().st_size,sha256=signature,decode_wall=wall,decode_cpu=cpu)
            freeze(ck,row);result.append(row)
            print(name,c,round(wall,2),flush=True)
    finally:model.close()
    freeze(dest,dict(model=name,weight_sha256=obj["sha256"],weight_bytes=obj["size"],weight_revision=obj["revision"],
                     dll_sha256=dll,backend="llama.cpp b13032 Windows x64 CPU",threads=4,gpu_layers=0,
                     context=768,token_header_sha256=manifest["header_sha256"],bos=bos,add_bos=add_bos,add_eos=add_eos,
                     opened_seconds=opened,opened_cpu=opened_cpu,seal_commit="d59a753",arrays=result))
if __name__=="__main__":
    names=sys.argv[1:] or list(NAMES)
    if any(name not in NAMES for name in names):raise ValueError("Unregistered GGUF name")
    for name in names:run(name)
