"""Verify every finite-panel packet radius against the native FP32-logit softmax.

This writer and reader implementation audit is supplementary side information.
It does not change any packet bytes or provide an implementation guarantee for
uninspected machines. The statistical bound assumes independent random words.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from paired_reference import PACK, from_bits, layouts, normalized, sparse_probabilities
from transfer_packets import ROOT, rows_lfm, rows_qwen
sys.path.insert(0,str(ROOT/"tests"))
from transfer_packet_audit import down, up, tree_sum, native_softmax, word_counts


def law(x):
    return np.ldexp(word_counts(x).astype(float), -53)


def enclose_model(qi):
    _,_,lo,hi=native_softmax(qi)
    ell=normalized(qi)
    z=qi.astype(float)
    err=max(up(ell-down(z-hi)).max(),up(up(z-lo)-ell).max())
    return ell,float(err)


def effective(rec,name,z,anchor,p):
    v=len(p)
    if name=="iid":
        eff=law(p)
        return eff,eff,1.,len(rec["ids"]),1.
    if name=="head_tail":
        ids=rec["ids"]
        tail=p.copy()
        tail[ids]=0
        t=float(rec["mass"])
        mass=law(tail)
        lo,hi=down(t*mass),up(t*mass)
        lo[ids]=hi[ids]=rec["prob"]
        return lo,hi,t,len(rec["tail"]),up(t+tree_sum(rec["prob"].astype(float),up))
    center=(sparse_probabilities(rec["ids"],from_bits(rec["loghead"]),v)
            if name=="residual" else np.exp(normalized(anchor)))
    plus=word_counts(np.maximum(p-center,0.))
    minus=word_counts(np.maximum(center-p,0.))
    t=float(rec["t"])
    signed=np.ldexp((plus-minus).astype(float),-53)
    return (down(center+down(t*signed)),up(center+up(t*signed)),t,len(rec["pos"]),
            up(tree_sum(center,up)+2*t))


def audit(mode,out):
    rawroot={"lfm":"lfm-transfer","lfm-cpu":"lfm-transfer-cpu","qwen":"qwen-public-transfer"}[mode]
    data=ROOT/"results"/("transfer-packets-"+mode)
    source=rows_qwen if mode=="qwen" else rows_lfm
    with np.load(data/"scores.npz") as records:
        pairs=records["pairs"]
        n=len(records["truth"])
        methods=["iid","head_tail","residual"]+([] if mode=="qwen" else ["anchor"])
        mu={k:records[k][:,0].mean(axis=0) for k in methods}
    m=len(pairs)
    accum={k:dict(bias=np.zeros(m),variance=np.zeros(m)) for k in methods}
    rows=[]
    # All seed-zero records can be loaded independently of the original writer.
    payload={k:(data/(k+"-seed0.bin")).read_bytes() for k in methods}
    for j,(_,z,q,anchor) in enumerate(source(ROOT/"build"/rawroot)):
        lo,hi,_,_=native_softmax(z)
        p=np.exp(normalized(z))
        enclosed=[enclose_model(qi) for qi in q]
        qnum=np.stack([l for l,_ in enclosed])
        eps=np.array([e for _,e in enclosed])
        loc=np.max(abs(qnum),axis=1)
        a,b=pairs.T
        scale=up(loc[a]+loc[b])
        u=2.**-53
        forms=layouts(len(z))
        # Widen the floating ranges for the subtraction of numerical log scores.
        span=np.asarray([np.ptp(qnum[x]-qnum[y]) for x,y in pairs])+8*u*scale
        for k in methods:
            rec=forms[k].decode(payload[k][j*PACK:(j+1)*PACK])[0]
            el,eh,t,L,amplitude=effective(rec,k,z,anchor,p)
            diff=np.maximum(abs(down(el-hi)),abs(up(eh-lo)))
            l1=tree_sum(diff,up)
            ops=len(z)+L+n+16
            gamma=ops*u/(1-ops*u)
            # p_star has mass one. Log-normalizer errors below refer to each
            # candidate; all finite arithmetic in the readout is charged separately.
            bias=up(l1*scale+eps[a]+eps[b]+gamma*amplitude*scale)
            width=span
            if k=="head_tail":
                mask=np.ones(len(z),bool)
                mask[rec["ids"]]=False
                tailq=qnum[:,mask]
                width=np.asarray([np.ptp(tailq[x]-tailq[y]) for x,y in pairs])+8*u*scale
            factor=2 if k in ("residual","anchor") else 1
            acc=accum[k]
            acc["bias"]=up(acc["bias"]+up(bias*(1+1e-12)))
            acc["variance"]=up(acc["variance"]+up(factor*(width*t)**2/L*(1+1e-12)))
            rows.append(dict(row=j,method=k,teacher_l1_upper=float(l1),
                             candidate_log_error_upper=float(eps.max()),bias_upper=float(bias.max())))
        if (j+1)%64==0:
            print(mode,j+1,flush=True)
    if j+1!=n:
        raise RuntimeError("Missing numerical audit rows")
    out.mkdir(exist_ok=True,parents=True)
    # Readout precision multiplier dominates final scalar arithmetic and log/sqrt
    # rounding; use integer upper bound on log to avoid any libm premise here.
    # The tight bound uses high-precision outward decimal log and sqrt.
    from decimal import Decimal, localcontext
    with localcontext() as c:
        c.prec=60
        log_upper=up(float(Decimal(40*m).ln().next_plus()))
        upper={}
        detail=[]
        for k,acc in accum.items():
            random=np.array([up(float((Decimal.from_float(float(v))*Decimal.from_float(float(log_upper))/2).sqrt().next_plus())) for v in acc["variance"]])
            rad=up((random+acc["bias"])/n*(1+1e-12)+1e-14)
            delta=mu[k][a]-mu[k][b]
            choice=int(mu[k].argmin())
            regret=float(max([0.]+[float(rad[h]+(delta[h] if x==choice else -delta[h])) for h,(x,y) in enumerate(pairs) if choice in (x,y)]))
            upper[k]=dict(choice=choice,determined=int((abs(delta)>rad).sum()),pairs=m,
                          regret_upper=regret,maximum_numerical_allowance=float((acc["bias"]/n).max()))
            for h,(x,y) in enumerate(pairs):
                detail.append(dict(method=k,a=int(x),b=int(y),estimate=float(delta[h]),halfwidth=float(rad[h]),
                                numerical_allowance=float(acc["bias"][h]/n)))
    for key,items in [("rows",rows),("bounds",detail)]:
        with (out/(mode+"-"+key+".csv")).open("w",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator="\n")
            w.writeheader(); w.writerows(items)
    (out/(mode+".json")).write_bytes((json.dumps(upper,indent=2)+"\n").encode())


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["lfm","lfm-cpu","qwen"])
    ap.add_argument("--out",type=Path,default=ROOT/"results/transfer-numeric")
    args=ap.parse_args()
    audit(args.mode,args.out)
