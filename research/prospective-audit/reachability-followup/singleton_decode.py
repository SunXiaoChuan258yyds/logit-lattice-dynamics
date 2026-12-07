"""Invert and replay a one-position, empty-prefix SmolLM2 decoder using its released numeric tensors."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import numpy as np
HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ROOT=STUDY.parents[1]
BASE=ROOT.parent
sys.path[:0]=[str(STUDY),str(ROOT/"experiments")]
from rank_native_gguf import inspect,digest_file
from released_readers import qeval
from pytorch_head import packet

def sha(x):return hashlib.sha256(x).hexdigest()

def metadata(path):
    # GGUF metadata has fixed-size numeric values and length-prefixed strings and arrays.
    formats={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
    with path.open("rb") as f:
        def num(s):return struct.unpack("<"+s,f.read(struct.calcsize("<"+s)))[0]
        def string():return f.read(num("Q")).decode("utf8")
        def value(t):
            if t==8:return string()
            if t!=9:return num(formats[t])
            elem,count=num("I"),num("Q")
            if elem==8:
                for unused in range(count):
                    length=num("Q");f.seek(length,1)
            else:f.seek(count*struct.calcsize(formats[elem]),1)
            return None
        assert f.read(4)==b"GGUF" and num("I")==3
        nt,nk=num("Q"),num("Q")
        data={}
        for unused in range(nk):
            k=string();v=value(num("I"))
            if k.startswith("llama.") or k=="general.architecture":data[k]=v
    return data

def ggml_calibration(path,out):
    from rank_native_api import Runtime,Model
    rt=Runtime(BASE/"native-cache/bin")
    m=Model(rt,path,threads=4,embeddings=False,context_size=32)
    try:np.save(out,m.decode([42],[1])[0][0],allow_pickle=False)
    finally:m.close()

def target_pair(W,gamma,eps,scale,ref,torch):
    t=torch
    I=np.frombuffer(ref[:1024],"<i8").copy()
    lp=t.tensor(np.frombuffer(ref[1024:1536],"<f4").copy(),dtype=t.float64)
    raw=(HERE/"rms-brackets.i64").read_bytes()
    assert sha(raw)=="119335df341235012808b90d26456f8d5e186973973391da7fc111c0b6b0e247"
    h=t.tensor(np.frombuffer(raw,"<i8").reshape(2,2,576).astype(float).mean(1)/2**44,dtype=t.float64)
    c=17.53676509857177734375
    targets=lp+c
    A=W[I]
    inv=A.T@t.linalg.inv(A@A.T)
    rows=[]
    for start in h:
        start=start+inv@(targets-A@start)
        p=(W@start).softmax(0)
        order=(W@start).argsort(descending=True).tolist()
        top=set(map(int,I))
        guards=[j for j in order if j not in top][:64]
        U=t.linalg.qr(W[list(I)+guards].T,mode="reduced").Q
        def null(x):return x-U@(U.T@x)
        a=null(p@W);a=a/t.linalg.norm(a)
        b=null(start/gamma.square());b=b-a*(a@b);b=b/t.linalg.norm(b)
        E=t.stack([a,b],dim=1)
        target2=576*(1-eps/scale**2)
        x=start.clone()
        for it in range(12):
            z=W@x;p=z.softmax(0)
            residual=t.stack([z.logsumexp(0)-c,(x/gamma).square().sum()-target2])
            J=t.stack([(p@W)@E,(2*x/gamma.square())@E])
            x=x-E@t.linalg.solve(J,residual)
        Z=W@x
        top_err=float((Z[I]-targets).abs().max())
        assert top_err<1e-10 and abs(float(Z.logsumexp(0))-c)<1e-10
        rerr=abs(float((x/gamma).square().sum())-target2)
        assert rerr<1e-9
        rows.append(x)
    return t.stack(rows)

class Decoder:
    def __init__(self,path,table,torch,eps):
        self.p=path;self.info=table;self.t=torch;self.eps=eps
    def tensor(self,key):
        info=self.info[key]
        dtype={"F16":"<f2","F32":"<f4"}[info["type"]]
        data=np.memmap(self.p,dtype,mode="r",offset=info["offset"],shape=tuple(info["shape"]))
        return self.t.tensor(np.asarray(data,dtype=np.float64),dtype=self.t.float64)
    def layer(self,i):
        return {k:self.tensor(f"blk.{i}.{k}.weight") for k in ("attn_norm","attn_q","attn_k","attn_v","attn_output","ffn_norm","ffn_gate","ffn_up","ffn_down")}
    def norm(self,x,g):return x*self.t.rsqrt(x.square().mean(-1,keepdim=True)+self.eps)*g
    def branch(self,x,w,k,explicit=False):
        t=self.t
        if k=="ffn":
            n=self.norm(x,w["ffn_norm"])
            return (t.nn.functional.silu(n@w["ffn_gate"].T)*(n@w["ffn_up"].T))@w["ffn_down"].T
        n=self.norm(x,w["attn_norm"])
        v=(n@w["attn_v"].T).reshape(-1,3,1,64).repeat_interleave(3,dim=1)
        if explicit:
            q=(n@w["attn_q"].T).reshape(-1,9,1,64)
            key=(n@w["attn_k"].T).reshape(-1,3,1,64).repeat_interleave(3,dim=1)
            # Rotary position zero is the identity. There is exactly one unmasked key per head.
            a=((q@key.transpose(-1,-2))/8).softmax(-1)
            assert bool((a==1).all())
            v=a@v
        return v.reshape(-1,576)@w["attn_output"].T
    def invert(self,y,tol,maxit):
        x=y.clone();logs=[]
        for i in reversed(range(30)):
            w=self.layer(i)
            for kind in ("ffn","attn"):
                target=x.clone();trial=x.clone()
                for it in range(1,maxit+1):
                    correction=target-trial-self.branch(trial,w,kind)
                    err=float(correction.abs().max())
                    if not np.isfinite(err) or err>1e7:break
                    if err<=tol:break
                    trial=trial+correction
                logs.append(dict(layer=i,sublayer=kind,iterations=it,direct_residual=err))
                if err>tol or not np.isfinite(err):return None,logs
                x=trial
        return x,logs
    def forward(self,x,W,gamma):
        x=x.clone()
        for i in range(30):
            w=self.layer(i)
            x=x+self.branch(x,w,"attn",True)
            x=x+self.branch(x,w,"ffn",True)
        h=self.norm(x,gamma)
        # Evaluate the two inputs as separate one-token examples.
        return self.t.stack([W@v for v in h]),x,h

def run(out,replay=False):
    path=BASE/"publisher-transfer/weights/smol135-teacher.gguf"
    declared=json.loads((STUDY/"head-conditioned/teacher-packets.json").read_bytes())["models"]["teacher"]["sha256"]
    assert digest_file(path)==declared
    table=inspect(path,tensor_table=True);m=metadata(path)
    assert m["general.architecture"]=="llama" and m["llama.block_count"]==30 and m["llama.attention.head_count"]==9 and m["llama.attention.head_count_kv"]==3
    eps=float(m["llama.attention.layer_norm_rms_epsilon"])
    assert 0<eps<.001
    torch,lib=qeval(BASE/"prospective-corpus/qeval-source.py")
    torch.set_num_threads(2)
    model=Decoder(path,table,torch,eps);W=model.tensor("token_embd.weight");gamma=model.tensor("output_norm.weight")
    ref=(HERE/"observed.qeval").read_bytes()
    assert sha(ref)=="d7cdd53e9f9092228b5775303ec36292fcb4056cd9040aba900fa9ec51f26030"
    cand=[]
    cc=json.loads((STUDY/"head-conditioned/candidate-rows.json").read_bytes())
    for n in ("bartowski","mradermacher"):
        row=cc["models"][n]["rows"][1]
        p=STUDY/"head-conditioned/data"/row["row"]
        assert row["document"]=="lambada-1790" and sha(p.read_bytes())==row["row_sha256"]
        cand.append(torch.tensor(np.load(p,allow_pickle=False),dtype=torch.float64).log_softmax(-1))
    if replay:
        raw=(HERE/"singleton-inputs.f64").read_bytes()
        x=torch.tensor(np.frombuffer(raw,"<f8").reshape(2,576).copy(),dtype=torch.float64)
        rec=json.loads((HERE/"singleton.json").read_bytes())
        assert sha(raw)==rec["inputs_sha256"]
        z,pre,h=model.forward(x,W,gamma)
        for i in range(2):
            pk=packet(lib["topk_of"],z[i].log_softmax(-1))
            assert pk==ref
            c=float(z[i].softmax(-1)@(cand[1]-cand[0]))
            assert abs(c-rec["roots"][i]["contrast"])<1e-11
        print("Both physical one-token full-network records reproduced",sha(ref),flush=True)
        return
    with tempfile.TemporaryDirectory() as td:
        calib=Path(td)/"cal.npy"
        cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--ggml-calibration",str(calib)]
        subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        native=np.load(calib,allow_pickle=False).astype(float)
    zz,_,_=model.forward(W[42][None,:],W,gamma)
    zcpu=zz[0].numpy();diff=zcpu-native
    control=dict(token_id=42,ggml_top=int(native.argmax()),fp64_top=int(zcpu.argmax()),
                 logit_rmse=float(np.sqrt(np.mean(diff**2))),max_logit_difference=float(np.abs(diff).max()),
                 ggml_sha256=sha(native.astype("<f4").tobytes()),fp64_sha256=sha(zcpu.tobytes()))
    assert control["ggml_top"]==control["fp64_top"] and control["logit_rmse"]<.12
    attempts=[]
    for scale in (2.,8.,32.,128.):
        targets=target_pair(W,gamma,eps,scale,ref,torch)
        y=scale*targets/gamma
        # scale fixes the RMS denominator of the target pre-final vector.
        x,logs=model.invert(y,1e-11,60)
        result=dict(pre_final_rms_denominator=scale,inverse_steps=logs,inverse_finished=x is not None)
        attempts.append(result)
        print(scale,"inverse",len(logs),logs[-1],flush=True)
        if x is None:continue
        z,actual_pre,h=model.forward(x,W,gamma)
        roots=[]
        for i in range(2):
            logp=z[i].log_softmax(-1)
            pk=packet(lib["topk_of"],logp)
            roots.append(dict(complete_record_equal=pk==ref,physical_sha256=sha(pk),top_ids_equal=pk[:1024]==ref[:1024],
                equal_logprob_count=int(np.count_nonzero(np.frombuffer(pk[1024:1536],"<u4")==np.frombuffer(ref[1024:1536],"<u4"))),
                tail_equal=pk[-4:]==ref[-4:],contrast=float(z[i].softmax(-1)@(cand[1]-cand[0])),input_l2=float(x[i].norm()),
                max_pre_residual=float((actual_pre[i]-y[i]).abs().max()),max_hidden_residual=float((h[i]-targets[i]).abs().max()),
                dense_sha256=sha(z[i].numpy().tobytes())))
        result["physical_roots"]=roots
        if not (all(r["complete_record_equal"] for r in roots) and roots[0]["contrast"]>.0001 and roots[1]["contrast"]<-.0001):continue
        blob=x.numpy().astype("<f8").tobytes()
        (out/"singleton-inputs.f64").write_bytes(blob)
        info=dict(torch=str(torch.__version__),threads=torch.get_num_threads(),checkpoint_sha256=declared,
            head_sha256=table["token_embd.weight"]["sha256"],all_tensor_count=len(table),rms_epsilon=eps,
            input_contract="one externally supplied 576-dimensional binary64 embedding, no prefix or BOS, RoPE position zero",
            observed_sha256=sha(ref),inputs_sha256=sha(blob),control=control,attempts=attempts,roots=roots,
            candidate_npy_sha256=[cc["models"][n]["rows"][1]["row_sha256"] for n in ("bartowski","mradermacher")],
            token_embedding_l2_range=[float(W.norm(dim=1).min()),float(W.norm(dim=1).max())])
        (out/"singleton.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8",newline="\n")
        print(json.dumps(roots),flush=True)
        return
    (out/"singleton-failure.json").write_text(json.dumps(dict(control=control,attempts=attempts),indent=2)+"\n",encoding="utf-8",newline="\n")
    raise RuntimeError("No material full-network match within the stated scales and iteration limits")

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=HERE);ap.add_argument("--ggml-calibration",type=Path)
    ap.add_argument("--replay",action="store_true");args=ap.parse_args()
    if args.ggml_calibration:ggml_calibration(BASE/"publisher-transfer/weights/smol135-teacher.gguf",args.ggml_calibration)
    else:run(args.out,args.replay)
