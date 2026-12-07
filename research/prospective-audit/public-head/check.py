"""Regression for the writer and reader using a small public GGUF-shaped matrix."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from codec import PublicMatrix, certified_softmax, contrast_interval, decode, encode


class ToyMatrix(PublicMatrix):
    def __init__(self,rng):
        self.data=rng.normal(size=(53,5)).astype("<f2")
        self.vocab,self.width=self.data.shape
        self.info={"type":"F16","sha256":sha256(self.data.tobytes()).hexdigest()}


def verify():
    rng=np.random.default_rng(28)
    matrix=ToyMatrix(rng); binding="00"*32
    z=(rng.normal(size=(4,5))@matrix.data.astype(float).T).astype(np.float32)
    z[1]+=3.
    z[2,0]+=11.
    z[3]=0.
    data,rank,radii=encode(matrix,z,binding)
    assert rank==5 and radii[2]>max(radii[0],radii[1])
    center,r=decode(matrix,data,binding,len(z))
    for i in range(len(z)):
        teacher=certified_softmax(z[i])[0]
        center_sm=certified_softmax(center[i])
        assert sum(abs(teacher-center_sm[0]))/2<=r[i]
        candidates=rng.normal(size=(9,53)).astype(np.float32).astype(float)
        for a,b in combinations(candidates,2):
            za,zb=certified_softmax(a)[2],certified_softmax(b)[2]
            lo,hi=contrast_interval(center_sm,r[i],a,b,za,zb)
            observed=np.sum(teacher*(b-a))+np.logaddexp.reduce(a)-np.logaddexp.reduce(b)
            assert lo<=observed<=hi
    try:decode(matrix,data,"01"*32,len(z))
    except ValueError:pass
    else:raise AssertionError("Reader accepted wrong context binding")
    try:decode(matrix,data,binding,len(z)+1)
    except ValueError:pass
    else:raise AssertionError("Reader accepted a short panel")
    print(json.dumps(dict(rows=4,intervals=144,rank=rank,radii=radii)))


if __name__=="__main__":verify()
