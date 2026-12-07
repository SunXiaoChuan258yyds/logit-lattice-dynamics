"""Write replay packets without reading a catalogue or any candidate output."""
import argparse
import ctypes
import hashlib
import os
from pathlib import Path
import struct
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
AUDIT=HERE.parent
ROOT=AUDIT.parents[1]
WORK=ROOT.parent/"chronological-release"
OLD=ROOT.parent.parent/"q35-market"
sys.path[:0]=[str(AUDIT/"publisher-transfer"),str(AUDIT/"external-tasks")]
from study import WRITER,read,save,sha
from check_cpp_writer import compiled_writer
from market_fetch_reference import metadata,obtain
from run_capture import emit
import ucrt_log


def original():
    locked=read(HERE/"rows.json")
    spec=metadata(OLD,None,offline=True)
    q=[]
    for s in spec:
        obtain(OLD,s,None,offline=True)
        p=OLD/s["npy"]
        z=np.load(p,allow_pickle=False)
        assert z.dtype.str=="<f4" and z.shape==(248320,)
        q.append((s["case"],s["position"],z[:248070].copy()))
    expected=[(r["case"],i) for r in locked["qwen"] for i in r["positions0"]]
    assert expected==[(n,i) for n,i,z in q]
    g=next((WORK/"reference").rglob("input_0.pb"))
    out=g.parent/"output_0.pb"
    assert sha(g)==locked["gpt2"]["input_sha256"] and sha(out)==locked["gpt2"]["output_sha256"]
    b=g.read_bytes();assert b[:-64].hex()=="08010801080810074206696e707574314a40"
    assert list(struct.unpack("<8q",b[-64:]))==locked["gpt2"]["tokens"]
    b=out.read_bytes()
    prefix=bytes.fromhex("08010801080808d18803100142076f7574707574314aa09462")
    assert b.startswith(prefix) and len(b)==len(prefix)+8*50257*4
    z=np.frombuffer(b[len(prefix):],"<f4").reshape(8,50257)
    return {"qwen":q,"gpt2":[("onnx",i,row.copy()) for i,row in enumerate(z)]}


def scopes(family):
    return {"all":(0,168),"other":(0,88),"wiki":(88,168)} if family=="qwen" else {"all":(0,8)}


def produce(zig,output):
    receipt={};audit=read(AUDIT/"native/fullword/normalizer/evidence/ucrt-expf.json")
    assert ucrt_log.capture()==read(AUDIT/"native/fullword/normalizer/ucrt-log-tables.json")
    crt=ctypes.CDLL("ucrtbase.dll");crt._controlfp.argtypes=[ctypes.c_uint,ctypes.c_uint];crt._controlfp.restype=ctypes.c_uint
    assert crt._controlfp(0,0)==0x8001f and crt.fegetround()==0
    start=time.perf_counter()
    orig=original();read_seconds=time.perf_counter()-start
    with compiled_writer(WRITER,zig) as (cpp,build):
        assert build["ucrtbase_sha256"]==audit["ucrt_sha256"]
        for fam,rows in orig.items():
            start=time.perf_counter()
            assert all(np.isfinite(z).all() for _,_,z in rows)
            codes=[(cpp(z).tobytes(),z) for _,_,z in rows]
            cpp_seconds=time.perf_counter()-start
            docs=[{"index":f"{n}/{i}","corpus":fam} for n,i,z in rows]
            infos={}
            for sid,(a,b) in scopes(fam).items():
                dest=output/"packets"/fam/sid
                infos[sid]=emit(dest,[],docs[a:b],codes[a:b])
                assert read(dest/"meta.json")["names"]==[]
            raw=output/"escrow"/(fam+".npy");raw.parent.mkdir(exist_ok=True)
            np.save(raw,np.stack([r[2] for r in rows]),allow_pickle=False)
            receipt[fam]={"cpp_seconds":cpp_seconds,"scopes":infos,"escrow_sha256":sha(raw),"escrow_bytes":raw.stat().st_size}
    save(output/"producer.json",dict(writer=build,source_read_and_verification_seconds=read_seconds,families=receipt,
         visible="historical source rows, ordered token IDs and row metadata; no candidate identifiers"))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--zig",required=True,type=Path)
    p.add_argument("--output",type=Path,default=WORK);args=p.parse_args()
    produce(args.zig,args.output)
