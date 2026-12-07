"""Post-hoc compression of the fixed positive SmolLM2 witness into disjoint swaps."""
import json
import hashlib
import math
import numpy as np
from shared_permutation import load,OUT,cycle_stats
from market_score import certified_softmax,opened_bounds

def run():
    z,a,b,_=load('smol')
    perm=np.load(OUT/'smol-permutation.npy')
    v=z.shape[1]
    g=np.flatnonzero((z<np.partition(z,-512,axis=1)[:,-512,None]).all(axis=0))
    # Proposal budget named after seeing the dense fixed-map result.
    rng=np.random.default_rng(1207122)
    pairs=[(g,perm[g])]
    for _ in range(32):
        order=rng.permutation(g)
        k=len(g)//2
        pairs.append((order[:k],order[k:2*k]))
    p=np.stack([certified_softmax(x)[0] for x in z])
    d=b.astype(float)-a
    for ri in np.argsort(-p[:,g].sum(axis=1),kind='stable')[:32]:
        pos=np.argsort(np.argsort(p[ri,g],kind='stable'),kind='stable')
        aim=np.argsort(np.argsort(d[ri,g],kind='stable'),kind='stable')
        order=g[np.argsort(pos-aim,kind='stable')]
        pairs.append((order[:len(g)//2],order[::-1][:len(g)//2]))
    x=np.concatenate([l for l,_ in pairs]).astype(np.int64)
    y=np.concatenate([r for _,r in pairs]).astype(np.int64)
    keys=np.unique(np.minimum(x,y)*v+np.maximum(x,y))
    x,y=keys//v,keys%v
    gain=np.empty(len(x))
    for k in range(0,len(x),512):
        s=slice(k,k+512)
        gain[s]=np.mean((p[:,x[s]]-p[:,y[s]])*(d[:,y[s]]-d[:,x[s]]),axis=0)
    prev=json.loads((OUT/'smol-relaxation.json').read_bytes())['original'][0]
    used=np.zeros(v,bool)
    chosen=[]
    for i in np.argsort(-gain,kind='stable'):
        u,vv=x[i],y[i]
        if used[u] or used[vv] or gain[i]<=0: continue
        used[u]=used[vv]=True
        prev+=gain[i]
        chosen.append((int(u),int(vv)))
        if prev>0.000102: break
    order=np.arange(v,dtype=np.int32)
    for u,vv in chosen: order[u],order[vv]=vv,u
    bounds=[]
    support_ok=0
    for i,zz in enumerate(z):
        cutoff=np.partition(zz,-512)[-512]
        assert np.all(zz[used]<cutoff) and np.array_equal(np.sort(zz.view(np.uint32)),np.sort(zz[order].view(np.uint32)))
        support_ok+=1
        aa,bb=a[i].astype(float),b[i].astype(float)
        za,zb=certified_softmax(aa)[2],certified_softmax(bb)[2]
        bounds.append(opened_bounds(certified_softmax(zz[order]),aa,bb,za,zb))
    scale=1<<40
    lo=sum(math.floor(x[0]*scale) for x in bounds); hi=sum(math.ceil(x[1]*scale) for x in bounds)
    table=np.asarray(chosen,dtype='<u2')
    sf=OUT/'smol-sparse-swaps.bin'
    table.tofile(sf)
    r=dict(panel='smol',method='exploratory compression after fixed witness',swaps=len(chosen),channels=2*len(chosen),
           vocabulary=v,raw_swap_table_bytes=sf.stat().st_size,raw_swap_table_sha256=hashlib.sha256(sf.read_bytes()).hexdigest(),
           checked_equal_multisets_and_fixed_head_rows=support_ok,ticks=[lo,hi],denominator=len(z)*scale,
           nat=[math.nextafter(lo/(len(z)*scale),-math.inf),math.nextafter(hi/(len(z)*scale),math.inf)])
    (OUT/'smol-sparse.json').write_text(json.dumps(r,indent=2),'utf8')
    print(r,flush=True)

if __name__=='__main__':
    run()
