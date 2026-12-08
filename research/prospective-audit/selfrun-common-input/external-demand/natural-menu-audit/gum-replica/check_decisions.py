"""Stdlib verifier for every deterministic endpoint and every randomized primal/dual witness."""
from fractions import Fraction as Q
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys


def read(p):return json.loads(p.read_bytes())


def check(p):
    totals={};C=('control','rom','unsloth');D=('artemis','importance','static');target=Q(57,5000)
    for group in ('gum','holdout'):
        raw=read(p/(group+'-native.json'));result=read(p/(group+'-decisions.json'));assert Q(result['gamma'])==target;names=raw['names'];docs={r['document'] for r in raw['rows']}; count=0; lotteries=0
        for row in result['units']:
            if row['level']=='panel':rr=raw['rows']
            elif row['level']=='position':
                k,pos=row['unit'].split('@');rr=[r for r in raw['rows'] if r['document']==k and r['position']==int(pos)]
            else:rr=[r for r in raw['rows'] if r['document']==row['unit']]
            assert len(rr)==row['positions']
            s={(t,a):sum(Q(float.fromhex(r['scores'][i][j])) for r in rr)/len(rr) for i,t in enumerate(names) for j,a in enumerate(names) if i!=j}
            values={}
            for n in range(2,len(names)+1):
                for offered in combinations(names,n):
                    compatible=set(C)-set(offered)
                    if not compatible:continue
                    E={(a,b):max(s[t,a]-s[t,b] for t in compatible) for a in offered for b in offered};values[offered]=min(max(E[a,b] for b in offered) for a in offered)
                    if len(offered)==2:
                        saved=row['projected_pair_choices']['/'.join(offered)];winner=saved['action'];assert Q(saved['worst'])==values[offered]==max(E[winner,b] for b in offered)
            for kind,small,large in [('restricted',[v for d,v in values.items() if len(d)==2 and set(d)<=set(D)], [values[D]]),('whole',[v for d,v in values.items() if len(d)==2],list(values.values()))]:
                b,f=max(small),max(large);saved=row[kind];assert (Q(saved['B']),Q(saved['F']),Q(saved['delta']),saved['strict_interval'],saved['cross_gamma'])==(b,f,f-b,b<f,b<=target<f)
            for d in [D,*combinations(D,2)]:
                saved=row['mixed']['full'] if d==D else row['mixed']['pairs']['/'.join(d)];v=Q(saved['value']);x={a:Q(z) for a,z in saved['action_lottery'].items()};prior={t:Q(z) for t,z in saved['teacher_prior'].items()};assert list(x)==list(d) and set(prior)==set(C) and min(x.values())>=0 and min(prior.values())>=0 and sum(x.values())==sum(prior.values())==1
                regret={(t,a):s[t,a]-min(s[t,b] for b in d) for t in C for a in d};assert max(sum(x[a]*regret[t,a] for a in d) for t in C)==v==min(sum(prior[t]*regret[t,a] for t in C) for a in d);lotteries+=1
            assert Q(row['mixed']['max_pair'])==max(Q(v['value']) for v in row['mixed']['pairs'].values())
            count+=1
        for level,group_summary in result['summary'].items():
            units=[r for r in result['units'] if r['level']==level]
            for kind,stats in group_summary.items():
                assert stats['cross_gamma']==sum(u[kind]['cross_gamma'] for u in units) and stats['strict_interval']==sum(u[kind]['strict_interval'] for u in units) and stats['total']==len(units)
        totals[group]={'scored_rows':len(raw['rows']),'units_verified':count,'lotteries_verified':lotteries,'native_reference_sparse_identical':raw['dense_sparse_checked'],'data_sha256':hashlib.sha256((p/(group+'-native.json')).read_bytes()).hexdigest()}
    forward=read(p/'gum-forwards.json');assert len(forward['complete'])==6 and not any(forward['gum24_vs_holdout24_32gram_matches_by_article'].values());assert read(p/'gum-score-check.json')['off_diagonal_bit_matches']==30
    return totals


if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent),indent=2))

