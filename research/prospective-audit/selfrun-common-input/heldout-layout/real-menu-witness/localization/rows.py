"""Bind the old physical worlds and enclose each directed candidate contrast by position."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
HERE=Path(__file__).resolve().parent
OLD=HERE.parent
sys.path.insert(0,str(OLD))
import verify as prior
from reconstruct import WORK, alternative, corpus, sha
import numpy as np


def bind(path,rev):
    root=OLD.parents[4]
    rel=path.relative_to(root).as_posix()
    frozen=subprocess.check_output(["git","-C",str(root),"show",rev+":"+rel])
    raw=path.read_bytes()
    if path.suffix==".gz":assert frozen==raw
    else:assert frozen.replace(b"\r\n",b"\n")==raw.replace(b"\r\n",b"\n")
    subprocess.run(["git","-C",str(root),"merge-base","--is-ancestor",rev,"HEAD"],check=True)


def save(path,data):
    blob=(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if path.exists():assert path.read_bytes()==blob
    else:
        with path.open("xb") as f:f.write(blob)


def run(lock):
    bind(HERE/"PROTOCOL.md",lock)
    for name in ("verified.json","recipes.json","split-search.json.gz","verify.py","reconstruct.py"):
        bind(OLD/name,lock)
    verified=json.loads((OLD/"verified.json").read_bytes())
    assert verified["physical_replay"] is True
    spec=json.loads((OLD/"recipes.json").read_bytes())
    prior_search=json.loads(gzip.decompress((OLD/"split-search.json.gz").read_bytes()))
    menus=prior_search["menu_source"]
    assert len(menus)==8 and set(menus)==set(verified["menus"])
    mats,heads=corpus(spec,WORK)
    worlds={w:alternative(w,spec["worlds"],mats,heads) for w in ("source","ddd-dug","ugd-udg")}
    assert {w:sha(b"".join(rows)) for w,rows in worlds.items()}==verified["world_sha256"]
    docs=prior_search["documents"]
    assert docs==list(spec["pure_files"]) and len(docs)==6 and prior_search["rows"]==list(range(12,24))
    assert all(prior_search["physical"][w][d]["pure"]["sha256"]==spec["pure_files"][d] for w in worlds for d in docs)
    assert all(prior_search["physical"][w][d]["pure"]["equals_authentic"] for w in worlds for d in docs)
    names=sorted({n for menu in menus for n in menu.split("/")})
    pairs=sorted({(min(a,b),max(a,b)) for menu in menus for a in menu.split("/") for b in menu.split("/") if a!=b})
    arr={n:[np.frombuffer(x,"<f4").astype(float) for x in mats[n]] for n in names}
    table=prior.weight_table()
    norms={n:[prior.probabilities(z,table)[2:] for z in arr[n]] for n in names}
    data={}
    for w,rows in worlds.items():
        values={}
        for i,block in enumerate(rows):
            pl,ph,_,_=prior.probabilities(np.frombuffer(block,"<f4").astype(float),table)
            for a,b in pairs:
                d=arr[b][i]-arr[a][i]
                dl,dh=prior.down(d),prior.up(d)
                low=prior.directed_sum(prior.down(np.minimum(dl*pl,dl*ph)),True)
                high=prior.directed_sum(prior.up(np.maximum(dh*pl,dh*ph)),False)
                lo=prior.down(prior.down(low+norms[a][i][0])-norms[b][i][1])
                hi=prior.up(prior.up(high+norms[a][i][1])-norms[b][i][0])
                assert lo<=hi
                values.setdefault(a+"/"+b,[]).append([float(lo),float(hi)])
        for key,vals in values.items():
            a,b=key.split("/")
            totals=verified["independent_loss_enclosures"][w]
            lower,upper=prior.mean_bounds(vals)
            assert upper>=prior.down(totals[a][0]-totals[b][1]) and lower<=prior.up(totals[a][1]-totals[b][0])
        data[w]=values
    return dict(lock=lock,documents=docs,indices=prior_search["rows"],menus=menus,world_sha256=verified["world_sha256"],
                prior_sha256={p:sha((OLD/p).read_bytes()) for p in ("verified.json","recipes.json","split-search.json.gz")},
                pure_files=spec["pure_files"],row_hashes={w:[sha(x) for x in rows] for w,rows in worlds.items()},
                contrasts=data)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lock",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    save(a.out,run(a.lock))
