import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k]="1"
os.environ["ATEN_CPU_CAPABILITY"]="avx2"
from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ROOT=STUDY.parents[2]
RAW=ROOT.parent/"shared-stability-raw"
PREV=ROOT.parent/"shared-head-raw"
WIT=STUDY/"heldout-layout/real-menu-witness"
sys.path[:0]=[str(STUDY/"shared-head"),str(WIT)]
import native_state
from native_state import WORK, BIN, WEIGHT, digest_file, read
from head import SharedHead
from reconstruct import corpus,alternative
from search import bm,r,physical_row
spec=importlib.util.spec_from_file_location("witness_verifier",WIT/"verify.py")
verifier=importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)

def save(path,data):
    path.write_bytes((json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("utf8"))

def prob(x):
    a=x.astype(float)
    a=np.exp(a-np.max(a,axis=-1,keepdims=True))
    return a/a.sum(axis=-1,keepdims=True)

def source():
    prev=read(STUDY/"shared-head/linear-results.json")["native"]
    assert digest_file(PREV/"hidden.npy")==prev["hidden_sha256"]
    assert digest_file(PREV/"native-logits.npy")==prev["new_logits_sha256"]
    h=np.load(PREV/"hidden.npy",allow_pickle=False)
    z=np.load(PREV/"native-logits.npy",allow_pickle=False)
    return h,z

def arrays():
    spec=read(WIT/"recipes.json")
    mats,ids=corpus(spec,WORK)
    m={k:np.stack([np.frombuffer(b,"<f4") for b in rows]) for k,rows in mats.items()}
    targets={w:np.frombuffer(b"".join(alternative(w,spec["worlds"],mats,ids)),"<f4").reshape(12,-1) for w in spec["worlds"]}
    return m,targets,ids

def model(h,z,target):
    left,s,v=np.linalg.svd(h.astype(float),full_matrices=False)
    D=(left.T@(target.astype(float)-z.astype(float)))/s[:,None]
    return SharedHead(np.ascontiguousarray(v.T),np.ascontiguousarray(D))

def runtime():
    rt=r.qeval(r.QEV)
    meta=read(WIT.parent/"lfm350-packets.json")["torch"]
    assert rt[0].__version__==meta["version"] and rt[0].get_num_threads()==1 and rt[0].backends.cpu.get_cpu_capability()=="AVX2"
    assert digest_file(Path(rt[0].__file__).parent/"lib/torch_cpu.dll")==meta["binary"]
    return rt
