"""Measure actual frozen-state perturbations and decoded tensor Frobenius distances."""
from basis import BIN,HERE,RAW,ROOT,STUDY,WEIGHT,WIT,digest_file,np,prob,read,save,source
import ctypes as C
import os
from pathlib import Path
import subprocess
import sys
from rank_native_gguf import inspect
from rank_hidden_control import Projection
sys.path.insert(0,str(STUDY.parent/"forward-window"))
from identity import Traits

def decoded(path,head,dll):
    codes={"BF16":30,"Q4_0":2,"Q6_K":14}
    trait=dll.ggml_get_type_traits(codes[head["type"]]).contents
    transform=C.CFUNCTYPE(None,C.c_void_p,C.c_void_p,C.c_int64)(trait.decode)
    with path.open("rb") as f:
        f.seek(head["offset"])
        for start in range(0,head["shape"][0],256):
            n=min(256,head["shape"][0]-start)*head["shape"][1]
            raw=f.read(n//trait.block*trait.size)
            out=np.empty(n,dtype="<f4")
            transform(raw,out.ctypes.data,n)
            yield out.astype(float)

def run():
    heads=read(WIT.parent/"lfm350-objects.json")
    base=RAW/"baseline-q4_0.gguf"
    if not base.exists():
        args=[str(BIN/"llama-quantize.exe"),*heads["baseline"]["quantizer_options"],str(WEIGHT),str(base),"Q4_0","4"]
        with (RAW/"baseline.log").open("wb") as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
    assert digest_file(base)==heads["baseline"]["sha256"]
    h,z=source();h,z=h[12:],z[12:]
    src=inspect(WEIGHT)
    handle=os.add_dll_directory(str(BIN.resolve()))
    dll=C.CDLL(str((BIN/"ggml-base.dll").resolve()))
    dll.ggml_get_type_traits.argtypes=[C.c_int];dll.ggml_get_type_traits.restype=C.POINTER(Traits)
    preflight=read(STUDY.parent/"publisher-transfer/preflight.json")["files"]
    candidates={k:WEIGHT.parent/("lfm350-"+k+".gguf") for k in ("bartowski","mradermacher","quantfactory")}
    candidates["common-Q4_0"]=base
    result={}
    for name,path in candidates.items():
        ident=inspect(path)
        hsh=digest_file(path)
        if name=="common-Q4_0":
            assert all(rec["tensor_payload_sha256"][ident["tensor"]]==ident["sha256"] for rec in heads["recipes"].values())
        else:
            receipt=preflight["lfm350-"+name]
            assert hsh==receipt["sha256"]
            assert all(receipt[key]==preflight["lfm350-teacher"][key] for key in ("vocab_sha256","observed_ids_sha256"))
        sq=0.
        for a,b in zip(decoded(WEIGHT,src,dll),decoded(path,ident,dll),strict=True):
            sq+=float(np.sum(np.square(a-b)))
        kernel=Projection(BIN,path,ident,batch=2)
        try:
            out=np.concatenate([kernel(h[i:i+2]) for i in range(0,12,2)])
        finally:kernel.close()
        d=out.astype(float)-z
        result[name]=dict(frobenius=float(np.sqrt(sq)),rms=float(np.sqrt(np.mean(d*d))),per_row_oscillation=np.ptp(d,axis=1).tolist(),
             per_row_rms=np.sqrt(np.mean(d*d,axis=1)).tolist(),tv_mean=float(np.abs(prob(out)-prob(z)).sum(axis=1).mean()/2),
             head=ident,file_sha256=hsh,projection_sha256=__import__("hashlib").sha256(out.tobytes()).hexdigest())
        np.save(RAW/(name+"-projection.npy"),out)
        print(name,result[name]["frobenius"],result[name]["rms"],np.ptp(d,axis=1).max(),flush=True)
    save(RAW/"scale.json",result)

if __name__=="__main__":run()
