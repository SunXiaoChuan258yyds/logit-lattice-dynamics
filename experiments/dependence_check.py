"""Compute conditional bounds over all pivots and sign-sided quadrature for independent logits."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from dependence_envelope import independent
from joint_panel import write_csv
from pivot_envelope import all_pivots


@lru_cache(maxsize=None)
def radau(n):
    k=np.arange(1,n-1)
    j=np.diag(2*np.arange(n-1)+2.)+np.diag(np.sqrt(k*(k+1.)),1)+np.diag(np.sqrt(k*(k+1.)),-1)
    nodes,vec=np.linalg.eigh(j)
    return nodes,vec[0]**2/nodes


def signed_integral(base,w,r,n):
    # n-point left Gauss--Radau for the unit exponential weight. Its zero node
    # carries 1/n, and the function's limiting value there is E[Y].
    lower=independent(base,w,r,n)
    a=w/base
    ans=np.log(base)+float(a@r)/n
    nodes,masses=radau(n)
    for t,m in zip(nodes,masses):
        if m<1e-26: continue
        with np.errstate(divide="ignore"):
            prod=np.sum(np.log1p(r*np.expm1(-t*a)))
        ans+=m*(-np.expm1(prod))/t
    return lower,float(ans)


def parameters(z,p,grid,center):
    x=z-center
    step=np.exp2(np.maximum(np.frexp(np.abs(x))[1]-8,-133)) if grid=="bf16" else float(grid)
    r=x/step-np.floor(x/step)
    terms=p*np.exp(-r*step)
    return float(terms.sum()),terms*np.expm1(step),r


def run(cache,dest,model):
    with np.load(cache/f"joint-{model}.npz",allow_pickle=False) as f:
        zz,ids,pos=f["scores"],f["article_id"],f["position"]
    rows=[]
    for raw,doc,i in zip(zz,ids,pos,strict=True):
        z=raw.astype(float);p=np.exp(z-z.max());p/=p.sum()
        for grid,value,center in (("h.25",.25,0.),("h1",1.,0.),("h2",2.,0.),("bf16_raw","bf16",0.),("bf16_weighted","bf16",p@z)):
            b,w,r=parameters(z,p,value,center)
            result=all_pivots(b,w,r)
            active=(r>0)&(r<1)&(w>0)
            lo,hi=signed_integral(b,w[active],r[active],20)
            if hi-lo>1e-9:
                lo,hi=signed_integral(b,w[active],r[active],40)
            if not (-5e-12<=hi-lo<2e-8):
                raise ArithmeticError("Quadrature endpoints disagree")
            rows.append(dict(model=model,article=str(doc),position=int(i),grid=grid,
                        integral_lower=lo,integral_upper=hi,**result))
    dest.mkdir(exist_ok=True,parents=True)
    write_csv(dest/f"{model}-pivot.csv.gz",rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--model",required=True)
    ap.add_argument("--dest",type=Path,default=Path("results/joint"))
    a=ap.parse_args()
    run(a.cache,a.dest,a.model)
