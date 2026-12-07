"""Independently certify the one-open and two-open common Qwen permutations."""
import json
import math
import numpy as np
from shared_permutation import OUT,ROOT,load,partition,search,cycle_stats
from market_score import certified_softmax,opened_bounds

def run():
    z,a,b,cases=load('qwen')
    n,v=z.shape
    ids=np.flatnonzero((z<np.partition(z,-512,axis=1)[:,-512,None]).all(axis=0))
    identity=np.arange(v,dtype=np.int32)
    original=json.loads((OUT/'qwen-scores.json').read_bytes())['identity']
    nonzero={}
    scale=1<<40
    labels=sorted(set(cases))
    queries=[(label,[label]) for label in labels]
    two=json.loads((ROOT/'results/market/packet-only.json').read_bytes())['greedy_order'][:2]
    queries.append(('+'.join(two),two))
    for label,items in queries:
        rows=np.flatnonzero(np.isin(cases,items))
        groups=partition(z,ids,rows)
        active=[g for g in groups if np.any(z[:,g].view(np.uint32)!=z[:,g[:1]].view(np.uint32))]
        if active:
            d=b.astype(float)-a
            p=np.empty_like(z)
            for i,row in enumerate(z): p[i]=certified_softmax(row)[0]
            perm=search(p,d.astype(np.float32),active)
            reached=[];upper=[]
            for i,row in enumerate(z):
                relaxed=row.copy()
                for g in active:
                    order=g[np.argsort(d[i,g],kind='stable')]
                    relaxed[order]=np.sort(row[g],kind='stable')
                assert not (i in rows and not np.array_equal(row[perm].view(np.uint32),row.view(np.uint32)))
                aa=a[i].astype(float);bb=b[i].astype(float)
                za,zb=certified_softmax(aa)[2],certified_softmax(bb)[2]
                for target,table in [(row[perm],reached),(relaxed,upper)]:
                    table.append(opened_bounds(certified_softmax(target),aa,bb,za,zb))
            def total(intervals):
                ticks=[sum(math.floor(r[0]*scale) for r in intervals),sum(math.ceil(r[1]*scale) for r in intervals)]
                return dict(ticks=ticks,denominator=n*scale,nat=[math.nextafter(ticks[0]/(n*scale),-math.inf),math.nextafter(ticks[1]/(n*scale),math.inf)])
            attained,relaxed=total(reached),total(upper)
        else:
            perm=identity
            attained=relaxed=original
        nonzero[label]=dict(eligible_moving=sum(map(len,groups)),nonsingleton_classes=len(groups),
                            max_class=max(map(len,groups),default=1),attained=attained,relaxed=relaxed,**cycle_stats(perm))
    (OUT/'qwen-open-direct.json').write_text(json.dumps(nonzero,indent=2),'utf8')
    print('Opened',len(nonzero))
if __name__=='__main__':
    run()
