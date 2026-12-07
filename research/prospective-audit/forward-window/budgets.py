"""Commit the stronger, byte-matched qeval packets before any eligible release exists."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from released_readers import write_packet,QHASH

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):h.update(b)
    return h.hexdigest()

def build(work,qsrc):
    pred=json.loads((HERE.parent/"chronological-release/predictions.json").read_bytes())
    opened=json.loads((HERE.parent/"chronological-release/results.json").read_bytes())["scopes"]
    out={}
    with tempfile.TemporaryDirectory(prefix="prospective-widths-") as tmp:
        for family in ("qwen","gpt2"):
            original=work/"escrow"/(family+".npy")
            assert digest(original)==opened[family+"/all"]["truth"]["teacher_input"]["sha256"]
            rows=np.load(original,mmap_mode="r",allow_pickle=False)
            folder=work/"packets"/family/"all";m=json.loads((folder/"manifest.json").read_bytes());n,v=rows.shape
            assert digest(folder/"manifest.json")==pred["independent_writer_receipt"]["packet_hashes"]["packets/"+family+"/all/manifest.json"]
            receipt={}
            for depth,tier in m["prefix"].items():
                cap=n*1540+tier["bytes"];k=min(v-1,(cap//n-4)//12)
                dest=Path(tmp)/"qeval.bin";write_packet(rows,"qeval",k,dest,qsrc)
                assert dest.stat().st_size==n*(12*k+4)<=cap
                receipt[depth]=dict(cap_bytes=cap,k=k,actual_bytes=dest.stat().st_size,sha256=digest(dest))
            out[family]=dict(n=n,v=v,teacher_sha256=digest(original),qeval128_bytes=n*1540,qeval128_sha256=m["qeval_sha256"],
                             full_code_bytes=(folder/"native.bin").stat().st_size,tiers=receipt)
    return dict(writer_source_sha256=QHASH,families=out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--work",required=True,type=Path);p.add_argument("--qeval-source",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path);a=p.parse_args()
    obj=build(a.work,a.qeval_source)
    with a.out.open("xb") as f:f.write((json.dumps(obj,indent=2,sort_keys=True)+"\n").encode())
