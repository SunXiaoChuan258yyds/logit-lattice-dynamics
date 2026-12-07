"""Candidate-aware threshold bounds from released high words, matrix and the 4-byte residual. No teacher NPY access."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="4"
os.environ["OMP_NUM_THREADS"]="4"
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import time

import numpy as np
from select_documents import BASE, HERE, canonical, digest

sys.path[:0]=[str(HERE.parents[2]/"experiments"),str(HERE.parent/"native"),str(HERE.parent/"public-head")]
from codec import PublicMatrix
from native_intervals import candidate_contrast,unpack
from verified_storage import exp_hat

GAMMA=.0001
PUBS=("bartowski","mradermacher","quantfactory")
NEG=-math.inf
POS=math.inf
PADDING=2.**-32


def safe_hash(path,expected):
    b=path.read_bytes()
    if digest(b)!=expected:raise ValueError("Payload digest differs "+path.name)
    return b


def intervals(payload,n,bits):
    s,_,k=unpack(payload,n,bits)
    if not 2**-30<=s<=32/65535:raise ValueError("Unsupported scale")
    width=2**(16-bits)
    # All table entries are exact dyadics in this range.
    k=k.astype(np.float64)
    lo=s*(k*width-.5-1/32)-16
    hi=s*((k+1)*width-.5+1/32)-16
    lo[k==0]=-np.inf
    return lo,hi


def prepare(A,lo,hi,eps,order):
    n,d=A.shape
    finite=np.isfinite(lo)
    seq=order[finite[order]]
    # The largest preregistered proposal set is used; certificate uses every vocabulary coordinate.
    if len(seq)<d:raise ValueError("Too few bounded rows")
    S=seq
    X=np.ascontiguousarray(A[S])
    mid=(lo[S]+hi[S])/2
    cf=np.linalg.inv(X.T@X)
    x0=cf@(X.T@mid)
    idx=np.arange(d)
    B=X[idx]
    C=np.linalg.inv(B)
    cbmax=float(np.abs(C).max())*max(1.,float(np.abs(B).max()))
    # Each binary64 dot has at most 2d roundings; the row sum contributes at most d further roundings.
    # Absolute padding uses d^3 Cmax Bmax, bounds all rows, and covers subnormal additives.
    q=float(np.max(np.abs(np.eye(d)-C@B).sum(1)))+2**-49*(d**3)*(1+cbmax)
    if not math.isfinite(q) or q>=1:raise ValueError("Failed certified anchor inverse")
    bx=B@x0
    xp=float(np.max(np.abs(x0)))
    dot_pad=(1+xp*max(1.,np.max(np.abs(B))))*d*d*2.**-50
    rad=np.maximum(abs(lo[S[idx]]-bx),abs(hi[S[idx]]-bx))+eps+dot_pad
    H=(1+PADDING)*(1+float(np.max(np.abs(C)@rad)))/(1-q)
    H=np.nextafter(H+xp,POS)
    if not np.isfinite(H):raise ValueError("Nonfinite hidden enclosure")
    return S,X,cf,mid,float(H),float(q)


def minimize_terms(c,lam,l,u,el,eu):
    # Numerical proposal only.
    left=c*el-lam*l
    right=c*eu-lam*u
    v=np.where(left<=right,l,u)
    use=(c>0)&(lam>0)
    v[use]=np.clip(np.log(lam[use]/c[use]),l[use],u[use])
    return v,float(np.sum(c*np.exp(v)-lam*v))


def propose(geometry,c,lo,hi,eps):
    S,X,cf,mid,H,_=geometry
    l=lo[S];u=hi[S];el=np.exp(l);eu=np.exp(u);g=c[S]
    def project(v):return v-X@(cf@(X.T@v))
    lam=project(g*np.exp(mid))
    best=np.zeros_like(lam)
    best_value=minimize_terms(g,best,l,u,el,eu)[1]
    target=float(np.sum(g*np.exp(mid)))
    scale=max(1e-7,1e-5*float(np.sum(np.abs(g)*np.exp(mid))))
    for it in range(40):
        v,score=minimize_terms(g,lam,l,u,el,eu)
        score-=eps*float(np.sum(abs(lam)))
        if score>best_value:
            best_value,best=score,lam.copy()
        direction=project(-v-eps*np.sign(lam))
        length=float(direction@direction)
        if not math.isfinite(length) or length<1e-26:break
        step=min(.1,max(scale/(it+1)**.5,target-score)/length)
        lam+=step*direction
    return best


def certified_lower(A,c,lo,hi,eps,S,lam,H):
    bounded=np.isfinite(lo)
    el=np.zeros_like(hi);el[bounded]=exp_hat(lo[bounded])
    eu=exp_hat(hi)
    vals=np.where(c>=0,c*el,c*eu)
    if np.any(lam):
        l,u,g=lo[S],hi[S],c[S]
        left=g*el[S]-lam*l
        right=g*eu[S]-lam*u
        limits=np.minimum(left,right)
        pos=g>0
        if np.any(pos):
            r=l[pos].copy()
            mutual=lam[pos]>0
            with np.errstate(over="ignore",under="ignore",divide="ignore"):
                r[mutual]=np.clip(np.log(lam[pos][mutual]/g[pos][mutual]),l[pos][mutual],u[pos][mutual])
            f=g[pos]*exp_hat(r)
            limits[pos]=np.minimum(f*(1+l[pos]-r)-lam[pos]*l[pos],f*(1+u[pos]-r)-lam[pos]*u[pos])
        vals[S]=limits
        # A real dot over each length<=128 block, then a sum of at most ceil(V/128) blocks.
        # gamma_(2*128+ceil(V/128)+3) <= 2^-40 on this vocabulary under binary64 operations.
        cols=np.zeros(A.shape[1],dtype=float)
        for i in range(0,len(S),128):
            ix=S[i:i+128]
            cols+=A[ix].T@lam[i:i+128]
        ll=float(np.sum(abs(lam)))*(1+PADDING)
        per_col=2**-40*(1+float(np.abs(A).max())*ll)
        resid=(float(np.sum(abs(cols)))+len(cols)*per_col)*(1+PADDING)
        penalty=H*resid+eps*ll
        lin_scale=ll*max(1.,float(np.abs(lo[S]).max()),float(np.abs(hi[S]).max()))
    else:
        penalty=0.;lin_scale=0.
    # Covers the relative exponential envelope 2^-46, roundings of each scalar expression,
    # and an arbitrary reduction of up to 49,152 numbers. Use a scale before cancellation.
    envelope=float(np.sum(abs(c)*eu))*(1+float(np.max(hi[bounded]-lo[bounded])) if bounded.any() else 1)
    allowance=PADDING*(1+envelope+lin_scale+penalty)
    lower=float(np.nextafter(float(np.sum(vals))-penalty-allowance,NEG))
    den_lo=float(np.nextafter(np.sum(el)*(1-PADDING),NEG))
    den_hi=float(np.nextafter(np.sum(eu)*(1+PADDING),POS))
    if not (den_lo>0 and math.isfinite(lower)):raise ValueError("Unsupported denominator or lower bound")
    return float(np.nextafter(lower/(den_hi if lower>=0 else den_lo),NEG))


def certificates(A,lo,hi,eps,geom,raw,offset):
    S,X,cf,mid,H,q=geom
    zero=np.zeros(len(S))
    # Propose at zero. Each frozen multiplier is checked again separately at all three levels.
    center_c=raw+offset
    lam=propose(geom,center_c,lo,hi,eps)
    bounds={}
    native={}
    for name,g in [("zero",0.),("material",GAMMA),("minus_material",-GAMMA)]:
        # Candidate offset and the decimal threshold both receive an outward allowance.
        c=np.nextafter(raw+offset-g-2**-38,NEG)
        a=certified_lower(A,c,lo,hi,eps,S,zero,H)
        b=certified_lower(A,c,lo,hi,eps,S,lam,H)
        bounds[name]=float(np.nextafter(g+max(a,b)-2**-48,NEG))
        native[name]=float(np.nextafter(g+a-2**-48,NEG))
    return dict(lower=max(bounds.values()),native_lower=max(native.values()),threshold_bounds=bounds)


def read_all():
    tp=json.loads(safe_hash(HERE/"teacher-packets.json","364a08db9ea9c2b729ecb8448d24ce76346835fb03a8a326d9c0fd185f7ae1b4"))
    cp=json.loads(safe_hash(HERE/"candidate-rows.json","70aeaef0cf1af81161d32da82eb7e15b11da99bd0410ad59fdaa6bbe60c652d5"))
    matrix=PublicMatrix(BASE/"publisher-transfer/weights/smol135-teacher.gguf")
    if tp["matrix"]["sha256"]!=matrix.info["sha256"]:raise ValueError("Head binding differs")
    W=matrix.rows(slice(None))
    A=np.column_stack((W,np.ones(len(W))))
    del W
    order=np.array(sorted(range(len(A)),key=lambda i: hashlib.sha256(f"head-slab-v1|{i}".encode("ascii")).digest()))
    output=[]
    for j,row in enumerate(tp["models"]["teacher"]["rows"]):
        name=row["document"]
        cad=[]
        for pub in PUBS:
            r=cp["models"][pub]["rows"][j]
            if r["document"]!=name or r["ids_sha256"]!=row["ids_sha256"]:raise ValueError("Mismatched rows")
            import io
            cad.append(np.load(io.BytesIO(safe_hash(HERE/"data"/r["row"],r["row_sha256"])),allow_pickle=False))
        contrasts={(i,k):candidate_contrast(cad[i],cad[k]) for i in range(3) for k in range(i+1,3)}
        for bits in (4,6,8):
            entry=row["bits"][str(bits)]
            b=safe_hash(HERE/"data"/entry["file"],entry["paid_sha256"])
            if digest(b[:-4])!=entry["native_sha256"]:raise ValueError("Native binding differs")
            lo,hi=intervals(b[:-4],len(A),bits)
            eps=struct.unpack("<f",b[-4:])[0]
            geom=prepare(A,lo,hi,eps,order)
            print(name,bits,len(geom[0]),flush=True)
            for (i,k),(d,off) in contrasts.items():
                first=certificates(A,lo,hi,eps,geom,d,off[0])
                other=certificates(A,lo,hi,eps,geom,-d,-off[1])
                L=first["lower"];U=-other["lower"]
                if L>U:raise ValueError("Inconsistent certified bounds")
                output.append({"document":name,"bits":bits,"pair":[PUBS[i],PUBS[k]],
                    "delta":"KL(teacher||first)-KL(teacher||second)",
                    "paid_bounds":[L,U],"native_bounds":[first["native_lower"],-other["native_lower"]],
                    "material_winner":PUBS[k] if L>GAMMA else PUBS[i] if U< -GAMMA else None,
                    "q_inverse":geom[-1],"hidden_inf_bound":geom[-2],"residual_f32":eps,
                    "lower_checks":first["threshold_bounds"],"minus_upper_checks":other["threshold_bounds"]})
    return {"rows":output,"primary":"four-bit paid lower bounds; material gap 0.0001 nats",
            "stock_kernel_status":"unproved dispatch; no stock head-only certificate",
            "capture_manifest_sha256":digest((HERE/"candidate-rows.json").read_bytes()),
            "packet_sha256":digest((HERE/"teacher-packets.json").read_bytes()),
            "reader_sha256":digest(Path(__file__).read_bytes())}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE/"predictions.json")
    a=p.parse_args()
    result=read_all()
    raw=canonical(result)
    with a.out.open("xb") as f:f.write(raw)
    print(digest(raw),flush=True)
