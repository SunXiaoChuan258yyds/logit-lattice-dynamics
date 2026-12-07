"""Replay preregistered-in-code exploratory schedules and the integer hindsight comparator."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from oracle import S,COST,find

def schedule(rng,groups,n):
    return [(int(i),stage) for group in groups for i in rng.permutation(n) for stage in group]

def assess(table,seq,nrows):
    lv=np.zeros(table.shape[0],dtype=np.int16)
    total=table[:,0].sum(0);cost=0;actions=[]
    threshold=nrows*S//10000
    for i,lev in seq:
        if np.all(total<=threshold):break
        old=lv[i]
        assert lev==old+1
        cost+=COST[lev]-COST[old]
        total+=table[i,lev]-table[i,old];lv[i]=lev
        actions.append([i,lev])
    return cost,lv,actions,total.tolist(),bool(np.all(total<=threshold))

def run(src,out):
    data=json.loads(src.read_bytes());T=np.array(data['doc_upper_ticks'],dtype=np.int64)
    n,m,_=T.shape;assert m==5 and data['nrows']==4*n
    V=data['vocab'];common=data['initial_bytes']
    assert V%8==0
    rng=np.random.Generator(np.random.PCG64(2026120719))
    groups=([ [1],[2],[3],[4] ],[ [1,2],[3,4] ],[ [1,2,3,4] ])
    labels=('stage','two_blocks','document','mixture')
    costs={k:[] for k in labels}
    best=[4]*n;best_cost=6*n;first=None;mix_counts=[0,0,0]
    for rep in range(1000):
        scripts=[schedule(rng,q,n) for q in groups]
        index=int(rng.integers(23));ix=0 if index<18 else (1 if index<21 else 2)
        mix_counts[ix]+=1
        for l,(name,seq) in enumerate(zip(labels,scripts)):
            u,levels,action,total,passed=assess(T,seq,data['nrows'])
            if not passed:raise ValueError('Full-word choice censored; no finite oracle on this cell')
            costs[name].append(u)
            if l==ix:
                costs['mixture'].append(u)
                if rep==0:first={'component':name,'seed':2026120719,'schedule':seq,'actual_purchases':action,'cost_units':u,'final_upper_ticks':total}
            if u<best_cost:best_cost=u;best=levels.tolist()
    uniform=[]
    for level,bits in enumerate((4,6,8,12,16)):
        vals=T[:,level,:].sum(0).tolist(); success=all(10000*x<=data['nrows']*S for x in vals)
        uniform.append({'bits':bits,'added_bytes':n*COST[level]*V,'total_bytes':common+n*COST[level]*V,'passed':success,'upper_ticks':vals})
    stop=next(e for e in uniform if e['passed'])
    oracle=find(T,data['nrows'],best);lb=oracle['lower_units'];ub=oracle['upper_units']
    oracle.update({'lower_added_bytes':lb*V,'upper_added_bytes':ub*V,'lower_total_bytes':common+lb*V,'upper_total_bytes':common+ub*V})
    results={}
    for name,values in costs.items():
        a=np.array(values,dtype=int);mean=math.fsum(values)/len(a)
        metric={'min':float(a.min()),'median':float(np.median(a)),'p90':float(np.quantile(a,.9)),
                'max':float(a.max()),'mean':mean}
        results[name]={'added_bytes':{k:v*V for k,v in metric.items()},'total_bytes':{k:common+v*V for k,v in metric.items()},
                       'mean_added_cost_to_oracle_ratio_bounds':[mean/ub if ub else None,mean/lb if lb else None],
                       'histogram_cost_units':dict(Counter(values)),'runs':len(values)}
    stem=src.name.replace('-ticks.json','')
    out.mkdir(parents=True,exist_ok=True)
    summary={'source_ticks_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'incumbent':data['incumbent'],'vocab':V,
             'document_ids':data['document_ids'],'rivals':data['rivals'],'nrows':data['nrows'],'initial_bytes':common,
             'price_per_unit':V,'policy_runs':results,'mixture_realized_counts':mix_counts,'uniform_stages':uniform,
             'uniform_stop':stop,'hindsight_oracle':oracle,'theoretical_mean_excess_ratio_bound':1+18*(n-1)/23}
    (out/(stem+'-simulated.json')).write_text(json.dumps(summary,indent=2)+'\n')
    (out/(stem+'-real-schedule.json')).write_text(json.dumps(first,indent=2)+'\n')
    print(stem,common,stop['bits'],lb,ub,[(n,x['added_bytes']['mean']) for n,x in results.items()],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('ticks',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();run(a.ticks,a.out)

