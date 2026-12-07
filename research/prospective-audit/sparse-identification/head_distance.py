"""Exact rational separation for the first Smol135 sparse witness and its authentic teacher row."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from fractions import Fraction as Q
import sys

os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
sys.path.insert(0,str(STUDY/"head-conditioned"))
from independent_certificate import exact_matmul_scaled
from reader import PublicMatrix

def integers(arr,bits):
    v=np.rint(arr.astype(float)*2**bits).astype(np.int64)
    if not np.array_equal(v.astype(float)*2.**(-bits),arr):raise ValueError("Array does not lie on the stated grid")
    return v

def float_grid(*arrays):
    return max(float(v).as_integer_ratio()[1].bit_length()-1 for arr in arrays for v in arr.reshape(-1))

def obj_sum(v):return sum(map(int,v))

def compute(work):
    case=json.loads((HERE/"normalizer.json").read_bytes())["cases"]["smol135/lambada"]
    row=case["rows"][0];wit=row["worlds"][0];assert row["id"]=="53" and wit["pair"]==[0,1]
    def load(name):return np.load(work/"smol135/capture"/name/"53.npy",allow_pickle=False)[0]
    z=load("smol135-teacher"); logits=[load(n).astype(float) for n in case["names"][:2]]
    packet=(work/"smol135/packets/lambada/qeval.bin").read_bytes()[:1540]
    assert hashlib.sha256(packet).hexdigest()==row["packet_sha256"]
    ids=np.frombuffer(packet,"<i8",128); free=np.flatnonzero(z.astype(float)<float(z[ids].min())-.001)
    ix=free[np.argsort((logits[1]-logits[0])[free],kind="stable")]
    alt=z.copy();alt[ix]=(np.sort(z[free]).astype(float)+wit["shift"]).astype("<f4")
    assert hashlib.sha256(alt.tobytes()).hexdigest()==wit["row_sha256"]
    matrix=PublicMatrix(work/"weights/smol135-teacher.gguf")
    h,_=matrix.fit(z[None,:]);h=h.reshape(-1)
    wh=24;hb=float_grid(h);zb=float_grid(z,alt)
    scale=max(wh+hb,zb); residual=[]
    for start in range(0,len(z),2048):
        sl=slice(start,start+2048)
        vals=exact_matmul_scaled(integers(h,hb)[None,:],integers(matrix.rows(sl),wh).T)[0]
        residual.extend(int(a)*2**(scale-zb)-int(b)*2**(scale-wh-hb) for a,b in zip(integers(z[sl],zb),vals))
    real=Q(max(residual)-min(residual),2**(scale+1))

    population=np.arange(0,matrix.vocab,48); n=len(population)
    A=np.column_stack((matrix.rows(population),np.ones(n)));ai=integers(A,wh)
    x=alt[population].astype(float);xi=integers(x,zb)
    B=np.linalg.pinv(A)
    lam=x-A@(B@x); lam/=np.linalg.norm(lam,1)
    bb,gb=28,35
    bi=np.rint(B*2**bb).astype(np.int64);g=np.rint(lam*2**gb).astype(np.int64)
    # All subsequent calculations use only integers/rationals, with exact split-limb products.
    identity=np.eye(A.shape[1],dtype=np.int64).astype(object)*2**(wh+bb)
    E=identity-exact_matmul_scaled(bi,ai)
    norm=Q(max(obj_sum(abs(row)) for row in E),2**(wh+bb))
    assert norm<1
    bnorm=Q(max(obj_sum(abs(row)) for row in bi),2**bb)
    gnorm=Q(obj_sum(abs(g)),2**gb)
    dual=exact_matmul_scaled(g[None,:],ai)[0]
    delta=Q(obj_sum(abs(dual)),2**(gb+wh))
    hcoef=bnorm/(1-norm)
    inner=abs(Q(sum(int(a)*int(b) for a,b in zip(g,xi)),2**(gb+zb)))
    xmax=Q(int(np.max(np.abs(xi))),2**zb)
    lower=(inner-delta*hcoef*xmax)/(gnorm+delta*hcoef)
    assert real<Q(8,1000) and lower>Q(90,100)
    return dict(model_matrix_sha256=matrix.info["sha256"],real_sha256=hashlib.sha256(z.tobytes()).hexdigest(),
                alternate_sha256=wit["row_sha256"],positions=len(z),rows_for_lower=n,columns=A.shape[1],
                observed_upper_exact=str(real),alternate_lower_exact=str(lower),inverse_residual=str(norm),
                B_inf=str(bnorm),dual_residual=str(delta),dual_l1=str(gnorm),dual_dot_abs=str(inner),target_max_abs=str(xmax),
                invariant="authentic distance < 0.008; alternate distance > 0.90 logit")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--work",type=Path,required=True)
    p.add_argument("--out",type=Path);a=p.parse_args();r=compute(a.work)
    if a.out:a.out.write_bytes((json.dumps(r,indent=2)+"\n").encode())
    print(r["invariant"],"upper",float(Q(r["observed_upper_exact"])),"lower",float(Q(r["alternate_lower_exact"])))
