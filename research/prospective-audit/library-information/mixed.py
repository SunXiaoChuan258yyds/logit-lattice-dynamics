"""Assemble attainable complete rankings from authenticated interchangeable rows."""
import argparse
from fractions import Fraction as Q
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import math

import numpy as np

HERE = Path(__file__).resolve().parent
GAMMA = Q(1,10000)


def load(width):
    key = f"qwen-prefix-{width}"
    info=json.loads((HERE/(key+".json")).read_bytes())
    data=(HERE/(key+"-rows.json.gz")).read_bytes()
    assert hashlib.sha256(data).hexdigest()==info["rows_gz_sha256"]
    raw=json.loads(gzip.decompress(data))
    options=list(info["teachers"])
    assert set(options)==set(raw)
    lohi=np.array([raw[n] for n in options]).transpose(1,0,2,3)
    return info,options,lohi


def seek(gaps, rng):
    """Heuristic search only. A durable lower bound uses the selected rows."""
    n,k,h=gaps.shape
    rows=np.arange(n)
    target=0.0003*n
    def polish(idx):
        idx=idx.copy()
        total=gaps[rows,idx].sum(0)
        for _ in range(28):
            improved=False
            for i in rng.permutation(n):
                if np.min(total)>2.01e-4*n:
                    return idx
                test=total-gaps[i,idx[i]]+gaps[i]
                losses=np.sum(np.maximum(0.,target-test)**2,axis=1)
                j=int(np.argmin(losses))
                if losses[j]<losses[idx[i]]-1e-16:
                    idx[i]=j
                    total=test[j]
                    improved=True
            if not improved:
                break
        return idx
    if np.min(gaps.max(1).sum(0)) <= 2e-4*n:
        return None
    def check(x):
        x=polish(x)
        return x if np.min(gaps[rows,x].mean(0))>2.000001e-4 else None
    x=check(np.argmax(gaps.mean(axis=2),axis=1))
    if x is not None:
        return x
    # Convex dual support bound and mixed starting assignments for hard orders.
    weights=np.ones(h)/h
    counts=np.zeros((n,k))
    norm=max(1e-8, np.max(np.sum(np.max(abs(gaps),axis=1),axis=0)))
    for i in range(1,651):
        chosen=np.argmax(gaps@weights,axis=1)
        score=gaps[rows,chosen].sum(0)
        if np.dot(weights,score) < 2e-4*n-1e-10:
            return None
        counts[rows,chosen]+=1
        weights*=np.exp(-3*score/(norm*np.sqrt(i)))
        weights/=weights.sum()
        if i in (10,30,80,180,350,650):
            for _ in range(4):
                u=rng.random(n)*i
                selected=(counts.cumsum(axis=1)<=u[:,None]).sum(axis=1)
                x=check(selected)
                if x is not None:
                    return x
    return None


def exact_margin(lohi, idx, order):
    # Subtracting separately outwards bounds and summing as rationals includes
    # all score and reduction error, including possible cancellation.
    n=len(idx)
    return min(sum((Q(float(lohi[i,j,b,0]))-Q(float(lohi[i,j,a,1])) for i,j in enumerate(idx)),Q(0))/n
               for a,b in zip(order,order[1:]))


def seek_lp(gaps, rng):
    # Solve the relaxation only as a proposal. Each row ultimately picks one
    # physical completion, which exact_margin checks without this dependency.
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, eye, hstack, kron
    n,k,h=gaps.shape
    zero_col=csr_matrix((n,1))
    aeq=hstack((kron(eye(n),np.ones((1,k))),zero_col),format="csr")
    aub=np.column_stack((-gaps.reshape(n*k,h).T, np.ones(h)))
    sol=linprog(np.r_[np.zeros(n*k),-1],A_ub=aub,b_ub=np.zeros(h),A_eq=aeq,b_eq=np.ones(n),
                bounds=[(0,None)]*(n*k)+[(None,None)],method="highs")
    assert sol.success,sol.message
    if -sol.fun < .0002*n-1e-9:
        return None
    mat=sol.x[:-1].reshape(n,k)
    options=[np.flatnonzero(row>1e-9).tolist() for row in mat]
    varying=[i for i,o in enumerate(options) if len(o)>1]
    # A basic solution has few fractional rows. Enumerate all choices there.
    idx=np.argmax(mat,axis=1)
    for selection in itertools.product(*(options[i] for i in varying)):
        idx[varying]=selection
        if np.min(gaps[np.arange(n),idx].mean(0))>2.000001e-4:
            return idx.copy()
    return None


def make(width, lp, source=None):
    info,opts,lohi=load(width) if source is None else source
    rng=np.random.default_rng(1947+width)
    names=info["names"]
    result=[]
    for order in itertools.permutations(range(len(names))):
        gaps=lohi[:,:,order[1:],0]-lohi[:,:,order[:-1],1]
        choices=seek_lp(gaps,rng) if lp else seek(gaps,rng)
        if lp and choices is None and np.min(gaps.max(1).mean(0))>2e-4:
            choices=seek(gaps,rng)
        if choices is not None:
            margin=exact_margin(lohi,choices,order)
            assert margin>2*GAMMA
            result.append({"order":[names[i] for i in order],"each_row_witness":list(map(int,choices)),
                           "minimum_adjacent_gap_lower":math.nextafter(float(margin),-math.inf)})
    return {"width":width,"prefix_sha256":info["prefix_sha256"],"row_scores_sha256":info["rows_gz_sha256"],
            "options":opts,"rows":len(lohi),"orders":result}


def verify(obj, source=None):
    info,opts,lohi=load(obj["width"]) if source is None else source
    assert obj["prefix_sha256"]==info["prefix_sha256"] and obj["row_scores_sha256"]==info["rows_gz_sha256"]
    assert opts==obj["options"] and obj["rows"]==len(lohi)
    names=info["names"]
    assert len(set(tuple(x["order"]) for x in obj["orders"]))==len(obj["orders"])
    for entry in obj["orders"]:
        assert sorted(entry["order"])==names
        idx=entry["each_row_witness"]
        assert len(idx)==len(lohi) and all(0<=j<len(opts) for j in idx)
        order=[names.index(a) for a in entry["order"]]
        x=exact_margin(lohi,idx,order)
        assert 2*GAMMA<Q(entry["minimum_adjacent_gap_lower"])<=x
    print(obj["width"],len(obj["orders"]),"pairwise incompatible physical panels",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--lp",action="store_true", help="use scipy.optimize.linprog when constructing witnesses")
    ap.add_argument("--width",type=int,choices=(4,6),action="append")
    args=ap.parse_args()
    for w in args.width or (4,6):
        file=HERE/f"qwen-prefix-{w}-mixed.json"
        if args.write:
            obj=make(w,args.lp)
            file.write_text(json.dumps(obj,separators=(",",":"))+"\n",encoding="utf-8")
        verify(json.loads(file.read_bytes()))


if __name__=="__main__":
    main()

