"""Independent first-position check using compensated sums; requires the joint prediction lock."""
import argparse
from itertools import combinations

import numpy as np
import math

from capture_qa import git_binding
from inputs import FAMILIES, HERE, PUBS, WORK, read, save, sha


def check(lock):
    git_binding(lock,"forecasts.json")
    forecast=read(HERE/"forecasts.json")["families"]
    result={}
    for f in FAMILIES:
        folder=WORK/f
        pack=read(folder/"packets/packets.json")
        assert sha(folder/"packets/packets.json")==forecast[f]["packets_sha256"]
        assert sha(folder/"teacher.npy")==pack["teacher_sha256"]
        z=np.load(folder/"teacher.npy",allow_pickle=False).astype(float)
        def normalize(x):
            center=x-x.max(axis=1,keepdims=True)
            return center-np.array([math.log(math.fsum(np.exp(row))) for row in center])[:,None]
        t=normalize(z)
        p=np.exp(t)
        risk={}
        for n,h in forecast[f]["candidate_sha256"].items():
            path=folder/(n+".npy")
            assert sha(path)==h
            a=np.load(path,allow_pickle=False).astype(float)
            q=normalize(a)
            risk[n]=np.array([math.fsum(row) for row in p*(t-q)])
        out={}
        for n,x in risk.items():
            out[n]=dict(mean=x.mean(),rows=x.tolist())
        for b,tier in forecast[f]["tiers"].items():
            for a,c in combinations(PUBS,2):
                diff=np.mean(risk[a]-risk[c])
                pair=a+"/"+c
                for bounds in (tier["paired"],tier["separate"],*[s["bounds"] for s in tier["sparse"].values() if s["status"]!="unavailable"]):
                    assert bounds[pair][0] <= diff <= bounds[pair][1]
        result[f]=out
        print(f,{n:round(v["mean"],8) for n,v in out.items()})
    save(WORK/"independent-first.json",dict(joint_lock=lock,risks=result))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--lock",required=True)
    check(p.parse_args().lock)
