"""Replay a released SmolLM2 terminal head around one authenticated context."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
from pathlib import Path
import argparse
import hashlib
import json
import sys
import subprocess
import struct
import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
HC = STUDY / "head-conditioned"
ROOT = STUDY.parents[1]
BASE = ROOT.parent
sys.path[:0] = [str(HC), str(STUDY), str(STUDY/"public-head"), str(ROOT/"experiments")]
from select_documents import select
from codec import PublicMatrix
from rank_native_api import Runtime, Model
from rank_hidden_control import Projection
from released_readers import qeval
from market_score import certified_softmax
from verified_storage import pair_sum

def sha(a):
    return hashlib.sha256(a).hexdigest()

def file_sha(path):
    with path.open("rb") as f:
        h=hashlib.sha256()
        for b in iter(lambda: f.read(1<<20), b""):
            h.update(b)
    return h.hexdigest()

def encoded(z, torch, api):
    pp=api["topk_of"](torch.from_numpy(z.copy()).log_softmax(-1),128)
    raw=pp.ids.numpy().astype("<i8").tobytes()+pp.logprobs.numpy().astype("<f4").tobytes()+pp.tail.numpy().astype("<f4").tobytes()
    assert len(raw)==1540
    return raw

def parts(z):
    p, e, bounds=certified_softmax(z)
    return p, float(e), bounds

def interval(z, d, offset):
    p,e,_=parts(z)
    center=float(pair_sum(p*d))
    err=e*float(np.ptp(d))+(1+np.max(np.abs(d)))*2**-35
    return [float(np.nextafter(center+offset[0]-err,-np.inf)),float(np.nextafter(center+offset[1]+err,np.inf))]

def load_case():
    doc=1
    locks=json.loads((HC/"teacher-packets.json").read_bytes())
    row=locks["models"]["teacher"]["rows"][doc]
    assert row["document"]=="lambada-1790"
    pubs=json.loads((HC/"candidate-rows.json").read_bytes())
    cc=[]
    hashes=[]
    for name in ("bartowski","mradermacher"):
        r=pubs["models"][name]["rows"][doc]
        path=HC/"data"/r["row"]
        assert file_sha(path)==r["row_sha256"]
        cc.append(np.load(path,allow_pickle=False).astype(float))
        hashes.append(r["row_sha256"])
    d=cc[1]-cc[0]
    a,b=[parts(x)[2] for x in cc]
    offset=[float(np.nextafter(a[0]-b[1],-np.inf)),float(np.nextafter(a[1]-b[0],np.inf))]
    path=BASE/"publisher-transfer/weights/smol135-teacher.gguf"
    assert file_sha(path)==locks["models"]["teacher"]["sha256"]
    mm=PublicMatrix(path)
    assert mm.info["sha256"]==locks["matrix"]["sha256"]
    return row,d,offset,path,mm,hashes

def real_curve(W,h,d,off):
    z=W@h
    ix=np.argsort(-z,kind="stable")
    base=ix[:128]
    mask=np.ones(len(z),bool)
    mask[base]=False
    p=np.exp(z-z.max());p/=p.sum()
    mean=p@d
    g=W.T@(p*(d-mean))
    obs=(W[base]-p@W)
    u,s,v=np.linalg.svd(obs,full_matrices=False)
    proj=g-v.T@(v@g)
    numerics=dict(jacobian_sigma_min=float(s[-1]),jacobian_sigma_max=float(s[0]),
                  projected_pair_gradient_norm=float(np.linalg.norm(proj)),gradient_norm=float(np.linalg.norm(g)),
                  cutoff_gap=float(z[ix[127]]-z[ix[128]]))
    # Hold 128 top logits exactly in real arithmetic, with near-cutoff tail guards, then restore the partition along n.
    results=[]
    for guard in (0,64,160,256):
        indices=ix[:128+guard]
        Q=np.linalg.qr(W[indices].T,mode="reduced")[0]
        def null(t):
            return t-Q@(Q.T@t)
        n=null(p@W)
        n/=np.linalg.norm(n)
        v=null(g);v-=n*(n@v);v/=-np.linalg.norm(v)
        U=W@v;N=W@n
        # scalar log-partition ratios use the original normalized masses
        B=np.zeros(len(z))
        for step in (0.1,0.3,1.,2.,4.,6.,8.,12.,16.,24.,32.):
            a=0.
            for unused in range(20):
                B=step*U+a*N
                mx=float(B.max());w=p*np.exp(B-mx);total=w.sum()
                val=mx+np.log(total)
                derivative=w@N/total
                if abs(val)<2e-14 or abs(derivative)<1e-12:break
                a-=np.clip(val/derivative,-10,10)
            zh=z+B
            delta=float(np.min(zh[base])-np.max(zh[mask]))
            prob=np.exp(zh-zh.max());prob/=prob.sum()
            val=float(prob@d+sum(off)/2)
            results.append(dict(guard=guard,step=step,normal_step=float(a),cutoff_gap=delta,logZ_residual=float(mx+np.log(total)),fixed_top_linf=float(np.abs(B[base]).max()),contrast=val))
    return numerics,results

def run(out):
    row,d,off,path,mm,hashes=load_case()
    source=BASE/"prospective-corpus/qeval-source.py"
    worker=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--writer'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    version_len=struct.unpack('<I',worker.stdout.read(4))[0]
    version=worker.stdout.read(version_len).decode('ascii')
    def enc(z):
        worker.stdin.write(np.asarray(z,dtype='<f4').tobytes());worker.stdin.flush()
        raw=worker.stdout.read(1540)
        if len(raw)!=1540:raise IOError('Incomplete writer output')
        return raw
    _,ctx=select(BASE/"external-tasks/lambada.parquet",BASE/"publisher-transfer/wiki.parquet")
    api_rt=Runtime(BASE/"native-cache/bin")
    model=Model(api_rt,path,threads=4,context_size=128,embeddings=True)
    project=Projection(BASE/"native-cache/bin",path,mm.info,batch=1)
    try:
        ids=model.tokens(ctx[1])
        assert sha(np.asarray(ids,"<i4").tobytes())==row["ids_sha256"]
        out_full,hidden=model.decode(ids,[len(ids)])
        h=hidden[0]
        z=project(hidden)[0]
        observed=np.load(HC/"data"/row["row"],allow_pickle=False)
        assert file_sha(HC/"data"/row["row"])==row["row_sha256"]
        pkt=enc(z)
        original=interval(z,d,off)
        input_edits=[]
        for loc in (0,len(ids)//2,len(ids)-2,len(ids)-1):
            new=ids[:loc]+ids[loc+1:]
            zout,hh=model.decode(new,[len(new)])
            pp=enc(zout[0])
            input_edits.append(dict(deleted_token_position=loc,token_ids_sha256=sha(np.asarray(new,"<i4").tobytes()),
                packet_sha256=sha(pp),same_full_record=pp==enc(out_full[0]),dense_row_sha256=sha(zout[0].tobytes())))
        counts=dict(proposals=0,different_logits=0,identical_records=0,nonconstant_logit_difference_and_equal_record=0,
                    material_reversals=0)
        best=None
        for i in np.argsort(np.abs(h),kind="stable")[:32]:
            for sign in (-1,1):
                val=np.float16(h[i])
                for jump in range(1,17):
                    val=np.nextafter(val,np.float16(sign*np.inf))
                    if jump not in (1,2,4,8,16):continue
                    h2=h.copy();h2[i]=float(val)
                    z2=project(h2[None,:])[0]
                    p2=enc(z2)
                    counts["proposals"]+=1
                    counts["different_logits"]+=bool(np.any(z2!=z))
                    counts["identical_records"]+=p2==pkt
                    dif=z2.astype(float)-z
                    if p2!=pkt or not np.ptp(dif)>0:continue
                    counts["nonconstant_logit_difference_and_equal_record"]+=1
                    ci=interval(z2,d,off)
                    counts["material_reversals"]+=ci[1]<-.0001 and original[0]>.0001 or ci[0]>.0001 and original[1]<-.0001
                    # Rigorous sharp tiny-movement signal from cancellation before summation, assessed separately.
                    effect=abs(sum(ci)-sum(original))/2
                    if best is None or effect>best["midpoint_change"]:
                        best=dict(component=int(i),float32_value=float(h2[i]),float32_original=float(h[i]),jump=jump,sign=sign,
                                  changed_logits=int(np.count_nonzero(dif)),oscillation=float(np.ptp(dif)),contrast=ci,
                                  midpoint_change=effect,logits_sha256=sha(z2.tobytes()),alternate_hidden_sha256=sha(h2.tobytes()))
        W=mm.rows(slice(None)).astype(float)
        rank,curve=real_curve(W,h.astype(float),d,off)
        receipt=dict(source_sha256=file_sha(source),torch_version=version,numpy_version=np.__version__,
             model_sha256=file_sha(path),matrix_sha256=mm.info["sha256"],dll_sha256=file_sha(BASE/"native-cache/bin/ggml-cpu-alderlake.dll"),
             llama_sha256=file_sha(BASE/"native-cache/bin/llama.dll"),document=row["document"],ids_sha256=row["ids_sha256"],
             archived_npy_sha256=row["row_sha256"],full_row_matches_archive=bool(np.array_equal(out_full[0],observed)),
             terminal_row_matches_full=bool(np.array_equal(out_full[0],z)),terminal_record_matches_full=enc(out_full[0])==pkt,
             full_record_sha256=sha(enc(out_full[0])),archived_record_sha256=sha(enc(observed)),terminal_record_sha256=sha(pkt),
             hidden_sha256=sha(h.tobytes()),terminal_logits_sha256=sha(z.tobytes()),candidate_hashes=hashes,
             terminal_contrast=original,token_input_edits=input_edits,terminal_search=counts,terminal_best=best,
             exact_model_numerical_jacobian=rank,exact_model_numerical_curve=curve)
        # The small starting state makes the terminal-only certificate independently replayable.
        (out/"anchor.f32").write_bytes(h.tobytes())
        (out/"anchor.qeval").write_bytes(pkt)
        (out/"results.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8",newline="\n")
        print(json.dumps({k:receipt[k] for k in ("full_row_matches_archive","terminal_row_matches_full","terminal_record_matches_full","terminal_search","terminal_best","exact_model_numerical_jacobian")}),flush=True)
        print("ideal feasible extrema",min(r["contrast"] for r in curve if r["cutoff_gap"]>0 and abs(r["logZ_residual"])<1e-10),flush=True)
    finally:
        project.close()
        model.close()
        worker.stdin.close();worker.wait(timeout=15)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument('--writer',action='store_true');a.add_argument("--out",type=Path,default=HERE);opt=a.parse_args()
    if opt.writer:
        torch, api=qeval(BASE/'prospective-corpus/qeval-source.py')
        ver=str(torch.__version__).encode('ascii')
        sys.stdout.buffer.write(struct.pack('<I',len(ver))+ver);sys.stdout.buffer.flush()
        while True:
            raw=sys.stdin.buffer.read(49152*4)
            if not raw:break
            if len(raw)!=49152*4:raise IOError('Partial logit row')
            sys.stdout.buffer.write(encoded(np.frombuffer(raw,'<f4'),torch,api));sys.stdout.buffer.flush()
    else:
        run(opt.out)
