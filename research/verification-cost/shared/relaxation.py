"""Compute the decisive rowwise relaxation early; independently uses full Qwen/Smol logits."""
import json
from pathlib import Path
import sys
import numpy as np
from shared_permutation import load, OUT, ROOT
from market_score import certified_softmax, opened_bounds
import math

def run(name):
    z,a,b,_=load(name)
    n,v=z.shape
    movable=np.ones(v,dtype=bool)
    for row in z:
        movable &= row < np.partition(row,-512)[-512]
    g=np.flatnonzero(movable)
    vals=[]
    ref=[]
    full=[]
    for i in range(n):
        aa=a[i].astype(float); bb=b[i].astype(float)
        dd=bb-aa
        t=certified_softmax(z[i])
        za,zb=certified_softmax(aa)[2],certified_softmax(bb)[2]
        ref.append(opened_bounds(t,aa,bb,za,zb))
        for idset,list_ in [(g,vals),(np.flatnonzero(z[i]<np.partition(z[i],-512)[-512]),full)]:
            perm=np.arange(v)
            perm[idset[np.argsort(dd[idset],kind='stable')]]=idset[np.argsort(z[i,idset],kind='stable')]
            # reuse the one teacher mass calculation exactly by indexing in the new order
            list_.append(opened_bounds((t[0][perm],t[1],t[2]),aa,bb,za,zb))
    def enclose(box):
        scale=1<<40
        lo=sum(math.floor(x[0]*scale) for x in box)
        hi=sum(math.ceil(x[1]*scale) for x in box)
        return [math.nextafter(lo/(n*scale),-math.inf),math.nextafter(hi/(n*scale),math.inf)]
    res=dict(panel=name,rows=n,vocab=v,eligible=len(g),original=enclose(ref),
             common_support_unshared_permutations=enclose(vals),own_tail_unshared_permutations=enclose(full))
    (OUT/(name+'-relaxation.json')).write_text(json.dumps(res,indent=2),'utf8')
    print(res,flush=True)

if __name__=='__main__':
    run(sys.argv[1])
