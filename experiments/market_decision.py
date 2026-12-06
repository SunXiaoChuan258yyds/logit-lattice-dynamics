"""Rebuild point rankings, uncertainty and certificates from the case-position tables."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

METHODS = ("dense","uniform512","grouped512","uniform32768","grouped32768")
GAMMA = .0001


def read(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes((json.dumps(obj,indent=2,allow_nan=False)+"\n").encode())


def write_rows(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def analyze(root,out):
    raw=read(root/"scores.csv")
    contrasts=read(root/"contrasts.csv")
    checks=read(root/"control.csv")
    names=sorted({r["candidate"] for r in raw})
    cases=sorted({r["case"] for r in raw})
    nc=len(cases)
    nn=len(names)
    if (nc,nn,len(raw),len(contrasts),len(checks))!=(21,5,840,1680,168):
        raise ValueError("Incomplete market panel")
    score=np.full((nc,8,nn,len(METHODS)),np.nan)
    upper=np.zeros((nc,8,nn,nn))
    for r in raw:
        score[cases.index(r["case"]),int(r["stratum"]),names.index(r["candidate"])]=[float(r[m]) for m in METHODS]
    if not np.isfinite(score).all():
        raise ValueError("Missing scores")
    seen=set()
    for r in contrasts:
        c,s=cases.index(r["case"]),int(r["stratum"])
        a,b=names.index(r["a"]),names.index(r["b"])
        key=(c,s,min(a,b),max(a,b))
        d=score[c,s,a,0]-score[c,s,b,0]
        if key in seen or a==b or not (float(r["lower"])<=d+1e-12 and float(r["upper"])>=d-1e-12):
            raise ValueError(f"Invalid interval or duplicate pair {key}")
        seen.add(key)
        upper[c,s,a,b]=float(r["upper"])
        upper[c,s,b,a]=-float(r["lower"])
    av=score.mean(axis=1)
    u=upper.mean(axis=1)
    exact=av[:,:,0,None]-av[:,None,:,0]
    books={}
    def point(means):
        baseline=means[:,0]
        return {m:dict(candidate=names[means[:,j].argmin()],regret=float(baseline[means[:,j].argmin()]-baseline.min()))
                for j,m in enumerate(METHODS)}
    groups={"panel":np.arange(nc),"wiki":np.array([i for i,c in enumerate(cases) if c.startswith("wiki2_")]),
            "authored":np.array([i for i,c in enumerate(cases) if not c.startswith("wiki2_")])}
    for key,ids in groups.items():
        means=av[ids].mean(axis=0)
        books[key]=dict(n_cases=len(ids),winners=point(means),mean_scores={name:dict(zip(METHODS,means[i].tolist())) for i,name in enumerate(names)})
    guess=names.index(books["panel"]["winners"]["uniform512"]["candidate"])
    rng=np.random.default_rng(20261207)
    draw=np.concatenate([rng.choice(ids,(10000,len(ids)),replace=True) for ids in (groups["authored"],groups["wiki"])],axis=1)
    resamples=av[draw].mean(axis=1)
    means=av.mean(axis=0)
    pairs=[]
    for a,b in itertools.combinations(range(nn),2):
        gaps=means[a]-means[b]
        boot=resamples[:,a]-resamples[:,b]
        for j,m in enumerate(METHODS):
            low,high=np.percentile(boot[:,j],[2.5,97.5])
            pairs.append(dict(a=names[a],b=names[b],reader=m,gap=float(gaps[j]),low=float(low),high=float(high),
                              flipped=bool(gaps[j]*gaps[0]<0),material_dense=bool(abs(gaps[0])>=GAMMA)))
    bs={m:{n:float(np.mean(resamples[:,:,j].argmin(axis=1)==i)) for i,n in enumerate(names)} for j,m in enumerate(METHODS)}
    percase=[]
    for i,c in enumerate(cases):
        for a,name in enumerate(names):
            percase.append(dict(case=c,candidate=name,**dict(zip(METHODS,av[i,a].tolist()))))
    out.mkdir(parents=True,exist_ok=True)
    write_rows(out/"pair-summary.csv",pairs)
    write_rows(out/"case-summary.csv",percase)
    def trajectory(order=None):
        opened=[]
        tally=u.sum(axis=0)
        hist=[]
        first=None
        for reads in range(nc+1):
            bounds=tally/nc
            regrets=bounds.max(axis=1)
            true_a=means[:,0].argmin()
            if first is None and np.min(regrets)<=GAMMA:
                first=reads
            if order is None:
                cert=sum(bounds[a,b]<0 or bounds[b,a]<0 for a,b in itertools.combinations(range(nn),2))
                cert_mat=sum((bounds[a,b]<0 or bounds[b,a]<0) and abs(means[a,0]-means[b,0])>=GAMMA for a,b in itertools.combinations(range(nn),2))
                hist.append(dict(reads=reads,upper_regret=float(regrets.min()),best_certified_upper=names[regrets.argmin()],
                                 strict_winner_certified=bool(all(bounds[true_a,b]<0 for b in range(nn) if b!=true_a)),
                                 certified_signs=int(cert),certified_material_signs=int(cert_mat),max_width=float((bounds+bounds.T).max())))
            if reads==nc:
                break
            if order is None:
                rival=max((b for b in range(nn) if b!=guess),key=lambda b:bounds[guess,b])
                left=[i for i in range(nc) if i not in opened]
                selected=max(left,key=lambda c:u[c,guess,rival]+u[c,rival,guess])
            else:
                selected=int(order[reads])
            opened.append(selected)
            tally=tally+exact[selected]-u[selected]
        if first is None:
            raise ValueError("Full replay failed to certify its own best action")
        return first,opened,hist
    first,opened,hist=trajectory()
    rng=np.random.default_rng(20261208)
    simulated=[trajectory(rng.permutation(nc))[0] for _ in range(1000)]
    # Enumerate subsets using two halves. Each row in a half contains joint
    # reductions for all other candidates, preserving their dependence.
    def half(rows):
        gain=np.zeros((1,nn))
        count=np.zeros(1,dtype=np.int16)
        for row in rows:
            gain=np.concatenate([gain,gain+row])
            count=np.concatenate([count,count+1])
        return gain,count
    oracle=nc
    for a in range(nn):
        if means[a,0]-means[:,0].min()>GAMMA:
            continue
        reduction=u[:,a]-exact[:,a]
        L,cL=half(reduction[:10]); R,cR=half(reduction[10:])
        target=u[:,a].sum(axis=0)-nc*GAMMA
        for l,n in zip(L,cL):
            ok=(R >= (target-l)).all(axis=1)
            if ok.any():
                oracle=min(oracle,int(n+cR[ok].min()))
    control_kl=np.array([float(r["kl"]) for r in checks])
    top=np.array([str(r["top1_match"]).lower() in ("1","true","1.0") for r in checks])
    control_by_case={c:float(np.mean([float(r["kl"]) for r in checks if r["case"]==c])) for c in cases}
    control=dict(mean_kl=float(control_kl.mean()),top1_agreement=float(top.mean()),max_case_mean=max(control_by_case.values()),
                 case_mean=control_by_case,passed=bool(control_kl.mean()<.002 and top.mean()>=.9))
    book=dict(units="nat/token",gamma=GAMMA,case_names=cases,candidates=names,winners=books["panel"]["winners"],
              subgroups=books,bootstrap_win_fraction=bs,control=control,audit=dict(greedy_order=[cases[i] for i in opened],
              greedy_certificate=first,trajectory=hist,min_read_gamma=oracle,random_first=simulated))
    from market_certificates import strict
    book["audit"]["outward"]=strict(root,cases,names,names[guess])
    dump(out/"decision.json",book)
    return book


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=Path("results/market"))
    p.add_argument("--out",type=Path,default=Path("results/market"))
    args=p.parse_args()
    summary=analyze(args.input,args.out)
    print(json.dumps(dict(winners=summary["winners"],reads=summary["audit"]["greedy_certificate"],control=summary["control"]["mean_kl"])))
