"""Score the locked GGUF panel, serializing the two equal-size reference packets first."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from rank_consumer import _bf16_round, cached_kld_rows, encode_teacher
from rank_moments import bounds, compile_packets, deserialize, moment_gap, nominal
from rank_native_gguf import load_head

ROOT = Path(__file__).resolve().parents[1]
KLIST = (192,512,8192,32768)
LOCK = "3aef3782facc9be6ac867fb5af986a3dd1d14deb"


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def save(out, name, rows):
    with (out/name).open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def array(cache, meta, key):
    path = cache/meta[key]
    if sha(path)!=meta[key+"_sha256"]:
        raise ValueError(f"Digest mismatch: {path}")
    return np.load(path,mmap_mode="r",allow_pickle=False)


def run(cache,out):
    manifest = json.loads((cache/"manifest.json").read_text(encoding="utf8"))
    if manifest["lock"]!=LOCK or sha(cache/"panel.json")!=manifest["panel_sha256"]:
        raise ValueError("Incorrect ranking panel")
    out.mkdir(parents=True,exist_ok=True)
    panel = json.loads((cache/"panel.json").read_text(encoding="utf8"))
    W = load_head(cache/manifest["head"]["file"],manifest["head"]).astype(float)
    wmax = float(abs(W).max())
    outputs = manifest["outputs"]
    names = manifest["candidates"]
    d = W.shape[1]
    teacher = array(cache,outputs["teacher"],"scores")
    ht = array(cache,outputs["teacher"],"hidden")
    moment,hidden = bytearray(),bytearray()
    chunk = 8
    for i in range(0,len(panel),chunk):
        m,h = compile_packets(teacher[i:i+chunk],ht[i:i+chunk],W)
        moment.extend(m)
        hidden.extend(h)
    for filename,data in (("moments.bin",moment),("hidden-replay.bin",hidden)):
        assert len(data)==len(panel)*(2*d+4)
        (out/filename).write_bytes(data)
    moment = (out/"moments.bin").read_bytes()
    hidden = (out/"hidden-replay.bin").read_bytes()
    print("Fixed and serialized reference packets", flush=True)
    z = {n:array(cache,outputs[n],"scores") for n in names}
    h = {n:array(cache,outputs[n],"hidden") for n in names}
    observations, pairs = [], []
    for start in range(0,len(panel),chunk):
        sl = slice(start,start+chunk)
        sub = panel[sl]
        def packet(raw):
            return raw[(2*d+4)*start:(2*d+4)*(start+len(sub))]
        native = {n:v[sl].astype(float) for n,v in z.items()}
        latent = {n:v[sl].astype(float) for n,v in h.items()}
        teacher_z = teacher[sl].astype(float)
        p = nominal(teacher_z)
        # Each candidate's normalizer is enclosed using the native FP32 logits.
        logz = {n:bounds(v)[2:] for n,v in native.items()}
        centers = {n:(lo+hi)/2 for n,(lo,hi) in logz.items()}
        pt_log = np.log(p)
        full = {n:np.sum(p*(pt_log-v),axis=1)+centers[n] for n,v in native.items()}
        sparse = {}
        for k in KLIST:
            ids,head = encode_teacher(teacher_z,k)
            floor = cached_kld_rows(ids,head,teacher_z,W.shape[0])
            for n in names:
                raw = cached_kld_rows(ids,head,z[n][sl],W.shape[0])
                if not np.isfinite(raw).all() or not np.isfinite(floor).all():
                    raise ValueError("Nonfinite score; downstream means require the same rows")
                sparse[k,n] = np.maximum(raw,0)
                for j,row in enumerate(sub):
                    observations.append(dict(doc=row["doc"],position=row["position"],k=k,candidate=n,
                        true_kl=full[n][j],cached_raw=float(raw[j]),cached=float(max(raw[j],0)),
                        floor_raw=float(floor[j]),floor=float(max(floor[j],0))))
        h16,tv = deserialize(packet(hidden),d)
        teacher_hat = nominal(h16 @ W.T)
        # Include the reader's softmax approximation in its TV-radius calculation.
        ql,qu,_,_ = bounds(h16 @ W.T)
        qguard = (np.maximum(abs(teacher_hat-ql),abs(qu-teacher_hat)).sum(axis=1)+1e-13)
        proj = {n:u @ W.T for n,u in latent.items()}
        latent_bf = {n:_bf16_round(u).astype(float) for n,u in latent.items()}
        proj_bf = {n:u @ W.T for n,u in latent_bf.items()}
        projected_lz = {n:bounds(proj[n])[2:] for n in names}
        for A,B in itertools.combinations(names,2):
            delta = native[B]-native[A]
            t = centers[A]-centers[B]+np.sum(p*delta,axis=1)
            ref_point = centers[A]-centers[B]+np.sum(teacher_hat*delta,axis=1)
            normalizer_guard = logz[A][1]-logz[A][0]+logz[B][1]-logz[B][0]
            ref_err = (tv*np.ptp(delta,axis=1)+qguard*abs(delta).max(axis=1)
                       +normalizer_guard+1e-9*(1+abs(delta).max(axis=1)))
            shared_args = (packet(moment),W)
            raw,lo,hi = moment_gap(*shared_args,latent[A],latent[B],native[A],native[B],
                logz[A],logz[B],proj[A],proj[B],wmax=wmax)
            bfp,bflo,bfhi = moment_gap(*shared_args,latent_bf[A],latent_bf[B],native[A],native[B],
                logz[A],logz[B],proj_bf[A],proj_bf[B],wmax=wmax)
            cp,clo,chi = moment_gap(*shared_args,latent[A],latent[B],proj[A],proj[B],
                projected_lz[A],projected_lz[B],proj[A],proj[B],wmax=wmax)
            canonical = ((sum(projected_lz[A])-sum(projected_lz[B]))/2
                         +np.sum(p*(proj[B]-proj[A]),axis=1))
            for j,row in enumerate(sub):
                pairs.append(dict(doc=row["doc"],position=row["position"],A=A,B=B,gap=t[j],
                    raw=raw[j],raw_lo=lo[j],raw_hi=hi[j],bf=bfp[j],bf_lo=bflo[j],bf_hi=bfhi[j],
                    replay=ref_point[j],replay_lo=ref_point[j]-ref_err[j],replay_hi=ref_point[j]+ref_err[j],
                    canonical_gap=canonical[j],canonical=cp[j],canonical_lo=clo[j],canonical_hi=chi[j],
                    **{f"k{k}":float(sparse[k,A][j])-float(sparse[k,B][j]) for k in KLIST}))
        print("Scored",start+len(sub),"/",len(panel),flush=True)
    save(out,"measurements.csv",observations)
    save(out,"pairs.csv",pairs)
    for name in ("manifest.json","panel.json"):
        (out/name).write_bytes((cache/name).read_bytes())


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,default=ROOT/"build/native-ranking")
    ap.add_argument("--out",type=Path,default=ROOT/"results/candidate-ranking")
    args=ap.parse_args()
    run(args.cache,args.out)
