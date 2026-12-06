"""Word-level Reuters test of a prospectively predicted sign change at one update."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import urllib.request
import zipfile

import numpy as np

from table import ROOT, write_json

K = 128
WIDTHS = (1.,2.,4.,6.,8.,12.,16.,32.)
SEEDS = tuple(range(601,607))
SHA = "9a59a43823f02a6e2777075c989a3dc454e4b6f68e0332ee3c0e8264075b62f5"


def docs(archive, partition, n):
    names = sorted((x for x in archive.namelist() if re.fullmatch("reuters/"+partition+"/[0-9]+", x)),
                   key=lambda s: hashlib.sha256(("onset-v1:"+s).encode()).digest())
    selected = []
    for name in names:
        words = re.findall("[a-z]+", archive.read(name).decode("latin1").lower())
        if len(words)>=66:
            selected.append((name,words[:130]))
        if len(selected)==n:
            return selected
    raise ValueError("Too few documents")


def encode(group, lexicon):
    return [np.array([lexicon.get(w,0) for w in words]) for _,words in group]


def features(tokens, e):
    return np.column_stack((np.ones(len(tokens)-2),np.tanh(e[tokens[:-2]]/2 + e[tokens[1:-1]])))


def model(train, seed):
    e = np.random.default_rng(seed).normal(0, .3, (K,12))
    f = np.concatenate([features(t,e) for t in train])
    labels = np.concatenate([t[2:] for t in train])
    W = np.zeros((K,f.shape[1]))
    np.add.at(W,labels,f)
    W -= f.sum(axis=0)/K
    return e, W/len(labels)


def shapes(z,y):
    v = np.sort(z,axis=1)[:,::-1]
    gaps = v[:,:-1] - v[:,1:]
    adv = z[np.arange(len(y)), y] - v[:,-1]
    return gaps, adv, v[:,0]-v[:,-1]


def curve(gaps,adv,h,fisher=False):
    u=np.arange(1,K)/K
    basis = u + .5*h*u*(1-u) if fisher else np.log1p(u*np.expm1(h))/h
    return gaps @ basis - adv


def root(gaps,adv):
    lo,hi=1e-8,128.
    if not curve(gaps,adv,lo)<0<curve(gaps,adv,hi):
        raise ValueError("No unique interior crossover in the search range")
    for _ in range(70):
        mid=(hi+lo)/2
        if curve(gaps,adv,mid)>0:
            hi=mid
        else:
            lo=mid
    return (lo+hi)/2


def stats(dataset,e,W):
    gs, av, d, clean = [],[],[],[]
    for t in dataset:
        z=features(t,e) @ W.T
        y=t[2:]
        gaps,adv,span=shapes(z,y)
        gs.append(gaps);av.append(adv);d.extend(span)
        clean.extend(np.log(np.exp(z).mean(axis=1))-z[np.arange(len(y)),y])
    return np.concatenate(gs).mean(axis=0),np.concatenate(av).mean(),float(max(d)),float(np.mean(clean))


def direct(z, y, h, rng):
    # Independently choose the phase inside each of 64 equal strata per observation.
    n=len(y)
    errors=np.zeros(n)
    for start in range(0,64,8):
        offsets=(np.arange(start,start+8)[:,None]+rng.random((8,n)))/64
        q=h*np.floor(z[None,:,:]/h+offsets[:,:,None])
        errors+=(np.log(np.exp(q).mean(axis=2))-q[:,np.arange(n),y]).sum(axis=0)
    return errors/64


def run(action, path):
    if not path.exists():
        path.parent.mkdir(exist_ok=True,parents=True)
        urllib.request.urlretrieve("https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/reuters.zip",path)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    with zipfile.ZipFile(path) as ar:
        dev=docs(ar,"training",384)
        held=docs(ar,"test",160) if action=="reveal" else None
    counts=collections.Counter(w for _,words in dev[:256] for w in words)
    lex={w:i+1 for i,w in enumerate(sorted(counts,key=lambda w:(-counts[w],w))[:K-1])}
    train,cal=encode(dev[:256],lex), encode(dev[256:],lex)
    fits=[model(train,s) for s in SEEDS]
    lockpath=ROOT/"forecasts/onset.json"
    if action=="predict":
        if lockpath.exists():raise FileExistsError(lockpath)
        moments=[stats(cal,e,W) for e,W in fits]
        gs=np.mean([m[0] for m in moments],axis=0)
        adv=np.mean([m[1] for m in moments])
        threshold=root(gs,adv)
        grid=[*WIDTHS,.75*threshold,1.25*threshold]
        predictions=[]
        for gaps,a,maximum,clean in moments:
            low,high=[float(curve(gaps,a,h)) for h in (1.,16.)]
            secant=lambda h:low+(h-1)*(high-low)/15
            predictions.append(dict(curve=[float(curve(gaps,a,h)) for h in grid],
                fisher=[float(curve(gaps,a,h,True)) for h in grid],clean=clean,
                secant=[secant(h) for h in grid],secant_root=1-low*15/(high-low),
                root=root(gaps,a),maximum_span=maximum))
        write_json(lockpath,dict(root=threshold,grid=grid,forecasts=predictions,sha256=SHA,
            train_docs=[x[0] for x in dev[:256]],cal_docs=[x[0] for x in dev[256:]]))
        print("calibration crossover",threshold, "bracket",grid[-2:])
        return
    lock=json.loads(lockpath.read_text(encoding="utf8"))
    test=encode(held,lex)
    out=ROOT/"results/onset"
    out.mkdir(parents=True,exist_ok=True)
    if (out/"measurements.npz").exists():raise FileExistsError(out/"measurements.npz")
    actual=np.zeros((len(fits),len(test),len(lock["grid"])))
    exact=np.empty_like(actual);maxtest=0.
    # Reusing random phases across grid widths pairs each test at the position level.
    for i,(e,W) in enumerate(fits):
        for j,t in enumerate(test):
            z=features(t,e) @ W.T
            y=t[2:];g,a,span=shapes(z,y);maxtest=max(maxtest,span.max())
            for k,h in enumerate(lock["grid"]):
                actual[i,j,k]=direct(z,y,h,np.random.default_rng(177000*i+j)).mean()
                exact[i,j,k]=curve(g.mean(0),a.mean(),h)
    np.savez_compressed(out/"measurements.npz", sampled=actual, integrated=exact,
                        length=np.array([len(t)-2 for t in test]))
    write_json(out/"metadata.json", dict(docs=[name for name,_ in held],max_span=float(maxtest),
        width_min=min(lock["grid"]), phases=64,seeds=SEEDS,sha256=SHA))
    print("held-out file saved; max observed span",maxtest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("predict","reveal"))
    parser.add_argument("--archive",type=Path,default=ROOT/".cache/reuters.zip")
    args=parser.parse_args()
    run(args.action,args.archive)
