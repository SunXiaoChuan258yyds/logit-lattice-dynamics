"""Reconstruct the registered comparisons. --documents also scores all B=2 updates
analytically and bootstraps full-vocabulary results across newsgroup documents.
These additional document intervals were proposed after the numerical lock.
"""
import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
import tarfile
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/noise"
PRE = ROOT/"forecasts/noise"


def readrows(file):
    with file.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def dump(data,file):
    file.write_text(json.dumps(data,sort_keys=True,indent=2)+"\n",encoding="utf8")


def binary_comparison():
    observed = readrows(OUT/"binary.csv")
    predicted = {(r["pair"],r["B"],r["h"]):r for r in readrows(PRE/"binary.csv")}
    doc_rows = readrows(OUT/"binary-documents.csv")
    by_doc = {}
    for pair in ("low","moderate"):
        by_doc[pair]={}
        for role in ("update","validation"):
            rs=sorted((r for r in doc_rows if r["pair"]==pair and r["role"]==role),key=lambda r:int(r["doc"]))
            assert len(rs)==768
            by_doc[pair][role]=np.array([[int(r["first"]),int(r["second"])] for r in rs])
    z=[]
    maes={}
    for pair in by_doc:
        train=by_doc[pair]["update"].sum(axis=0)
        valid=by_doc[pair]["validation"].sum(axis=0)
        p=train[0]/sum(train)
        v=valid[0]/sum(valid)
        errs=[]
        for row in observed:
            if row["pair"]!=pair:
                continue
            b,h=row["B"],float(row["h"])
            if b=="inf":
                vals=[(2*p-1,1.)]
            else:
                n=int(b)
                vals=[((2*k-n)/n,math.comb(n,k)*p**k*(1-p)**(n-k)) for k in range(n+1)]
            expected=0.
            for d,w in vals:
                mass=abs(d)*.1/h
                top=v if d>=0 else 1-v
                expected+=w*mass*(np.logaddexp(0.,h)-top*h-np.log(2.))
            err=abs(expected-float(row["draw"]))
            if b=="inf":
                assert err<1e-13
            else:
                se=float(row["draw_mcse"])
                z.append(err/se)
                pred=predicted[(pair,b,row["h"])]
                pop=predicted[(pair,"inf",row["h"])]
                y=float(row["draw"])
                errs.append([abs(y-float(pred["draw"])),abs(y-float(pop["draw"])),abs(y)])
        maes[pair]=np.mean(errs,axis=0).tolist()
    parity=readrows(OUT/"parity.csv")
    return dict(max_exact_binary_mcse=float(max(z)),max_parity_z=max(abs(float(r["z"])) for r in parity),
                flagged_parity=[r for r in parity if abs(float(r["z"]))>3],binary_mae=maes),by_doc


def context_comparison():
    observed=readrows(OUT/"context.csv")
    predicted={(r["B"],r["h"]):float(r["draw"]) for r in readrows(PRE/"context.csv")}
    err=[]
    for r in observed:
        b,h=r["B"],r["h"]
        if b!="inf":
            y=float(r["draw"])
            err.append([abs(y-predicted[b,h]),abs(y-predicted["inf",h]),abs(y)])
    return np.mean(err,axis=0).tolist()


def context_exact(qt,qv,g,h,k):
    """Both inputs are joint frequencies on four contexts times observed targets."""
    at=np.diff(np.log1p(np.arange(qt.shape[1]+1)*np.expm1(h)/k))/h
    tx=qt.sum(axis=1)
    vx=qv.sum(axis=1)
    independent=tx[:,None]*tx[None,:]
    same_label=qt@qt.T
    finite=0.
    for x in range(len(g)):
        lo=np.minimum.outer(g[x],g[x])
        hi=np.maximum.outer(g[x],g[x])
        finite+=vx[x]*np.sum((at[0]*hi+at[1]*lo)*independent+(at[0]-at[1])*lo*same_label)/2
    pop_strength=g@qt
    alignment=np.sum(qv*pop_strength)
    pop=vx @ np.sort(pop_strength,axis=1)[:,::-1] @ at
    return .1*np.array([finite-alignment,pop-alignment])


def check_collision_identity():
    g=np.array([[1.,.4],[.4,1.]])
    jt=np.array([[.1,.2,.25],[.3,.1,.05]])
    jv=np.array([[.2,.1,.1],[.3,.05,.25]])
    k=5
    h=1.5
    direct=0.
    for (a,i),u in np.ndenumerate(jt):
        for (b,j),v in np.ndenumerate(jt):
            for x,mass in enumerate(jv):
                row=np.zeros(k)
                row[i]+=.05*g[x,a]
                row[j]+=.05*g[x,b]
                edges=np.unique(np.r_[0,1-row/h,1])
                for l,r in zip(edges,edges[1:]):
                    vals=np.exp(h*np.floor(row/h+(l+r)/2))
                    direct-=(r-l)*u*v*(mass@np.log(k*vals[:3]/vals.sum()))
    assert abs(direct-context_exact(jt,jv,g,h,k)[0])<1e-15


def deep_checks(meta, by_doc, model, archive):
    from tokenizers import Tokenizer
    raw=archive.read_bytes()
    assert sha256(raw).hexdigest()==meta["corpus"]
    tkpath=model/"tokenizer.json"
    assert sha256(tkpath.read_bytes()).hexdigest()==meta["model_files"]["tokenizer.json"]
    tok=Tokenizer.from_file(str(tkpath))
    contexts=meta["contexts"]
    k=meta["K"]
    lookup=np.full(k,-1,dtype=int)
    lookup[contexts]=np.arange(len(contexts))
    splits=[]
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(raw)),mode="r:") as tar:
        members={}
        for member in tar.getmembers():
            path=member.name.removeprefix("./")
            if member.isfile() and re.fullmatch(r"20news-bydate-train/[^/]+/\d+",path):
                key=sha256(("noise-natural-v1|"+path).encode()).hexdigest()
                members[key]=member
        keys=sorted(members)
        for split,role in enumerate(("calibration","update","validation")):
            rows=[]
            block=keys[768*split:768*(split+1)]
            for doc,key in enumerate(block):
                data=tar.extractfile(members[key]).read().decode("latin1")
                body=data.replace("\r\n","\n").replace("\r","\n").partition("\n\n")[2]
                ids=np.array(tok.encode(body,add_special_tokens=False).ids[:256],dtype=int)
                if role!="calibration":
                    for name,cfg in meta["pairs"].items():
                        counts=[sum(ids[1:]==i) for i in cfg["ids"]]
                        assert np.array_equal(counts,by_doc[name][role][doc])
                c=lookup[ids[:-1]]
                mask=c>=0
                rows.append(np.column_stack([np.full(mask.sum(),doc),c[mask],ids[1:][mask]]))
            splits.append(np.vstack(rows))
    classes,reverse=np.unique(np.concatenate([x[:,2] for x in splits]),return_inverse=True)
    dim=len(classes)
    n=len(contexts)
    start=0
    for rows in splits:
        rows[:,2]=reverse[start:start+len(rows)]
        start+=len(rows)

    def normalized(rows,w=None):
        freq=np.bincount(dim*rows[:,1]+rows[:,2],weights=None if w is None else w[rows[:,0]],
                         minlength=n*dim).reshape(n,dim)
        return freq/freq.sum()

    cal,t,v=(normalized(s) for s in splits)
    g=np.array(meta["gram"])
    h=meta["contextual_width"]
    calibration=context_exact(cal,cal,g,h,k)
    validation=context_exact(t,v,g,h,k)
    obs={r["B"]:r for r in readrows(OUT/"context.csv") if float(r["h"])==h}
    assert abs(validation[1]-float(obs["inf"]["draw"]))<1e-13
    dev=(float(obs["2"]["draw"])-validation[0])/float(obs["2"]["mcse"])
    rng=np.random.default_rng(71395441)
    draws=[]
    for _ in range(2000):
        wt=rng.multinomial(768,np.full(768,1/768))
        wv=rng.multinomial(768,np.full(768,1/768))
        draws.append(context_exact(normalized(splits[1],wt),normalized(splits[2],wv),g,h,k))
    return dict(context_B2_population_exact={"calibration":calibration.tolist(),"holdout":validation.tolist()},
                B2_heldout_mc_z=float(dev),
                sensitivity_doc_intervals=np.quantile(draws,[.025,.975],axis=0).T.tolist(),
                context_occurrences=[len(x) for x in splits])


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("--documents",action="store_true")
    parser.add_argument("--model",type=Path,default=Path(tempfile.gettempdir())/"pretrain-renewal-pythia14m-20261205")
    parser.add_argument("--archive",type=Path)
    args=parser.parse_args()
    meta=json.loads((PRE/"selection.json").read_text())
    audit,doc=binary_comparison()
    audit["context_mae"]=context_comparison()
    check_collision_identity()
    if args.documents:
        archive=args.archive or Path(tempfile.gettempdir())/"logit-lattice-corpora"/meta["corpus"]
        audit.update(deep_checks(meta,doc,args.model,archive))
        dump(audit,OUT/"independent-check.json")
    print(json.dumps(audit,indent=2))


if __name__=="__main__":
    main()
