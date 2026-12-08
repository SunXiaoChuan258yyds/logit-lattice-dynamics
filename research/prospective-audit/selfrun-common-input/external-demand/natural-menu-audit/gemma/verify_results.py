"""Independent stdlib audit from binary64 hex. Swaps max over teacher and comparison action."""
from collections import defaultdict
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
import sys


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def records(p):
    with gzip.open(p,'rt',encoding='ascii') as stream:
        yield from map(json.loads,stream)


def check(folder):
    data = load(folder/'native-ledger.json'); report=load(folder/'menu-results.json')
    assert sha(folder/'native-ledger.json')==report['source_sha256']
    assert all(sha(folder/n)==s for n,s in report['record_sha256'].items())
    assert len(data['rows'])==24 and data['native_matches']==1344
    assert {k:v['distinct_named_weights'] for k,v in data['publisher_inventory'].items()}=={'pythia':5,'smol':5}
    assert all(not v['eligible_disjoint_3_by_3'] for v in data['publisher_inventory'].values())
    n=len(data['names']); all_=(1<<n)-1; ref=1<<data['names'].index('teacher')
    pool={'original7':(all_^ref,all_^ref),'service':(all_,all_^ref),'eight':(all_,all_)}
    pos=defaultdict(dict); whole=defaultdict(dict); cert=defaultdict(dict)
    for unit,role,c,d,b,f in records(folder/'local-positive.jsonl.gz'):
        assert (c,d) not in pos[unit,role]; pos[unit,role][c,d]=(b,f)
    for unit,role,c,p,d,b,f in records(folder/'all-cells.jsonl.gz'):
        assert c not in whole[unit,role]; whole[unit,role][c]=(p,d,b,f)
    for unit,role,c,d,b,f,w in records(folder/'material-certificates.jsonl.gz'):
        assert (c,d) not in cert[unit,role]; cert[unit,role][c,d]=(b,f,w)
    M=[tuple(i for i in range(n) if d>>i&1) for d in range(all_+1)]
    menus=[d for d in range(all_+1) if len(M[d])>=2]
    row_values=[[[None if q is None else Fraction.from_float(float.fromhex(q)) for q in rr] for rr in row['scores_hex']] for row in data['rows']]
    checked=0; certificate_count=0; positive_count=0; cell_count=0
    def bump(v,b,f,den):
        gap=f-b; mat=5000*gap>=den; e1=b*10000<=den<f*10000; e2=b*5000<=den<f*5000
        for name,yes in [('tested',True),('negative',gap<0),('equal',gap==0),('positive',gap>0),('material',mat),('cross_1e4',e1),('cross_2e4',e2),('material_cross_1e4',mat and e1),('material_cross_2e4',mat and e2)]:
            v[name]+=int(yes)
        v['max']=gap if v['max'] is None else max(v['max'],gap)
    grouped={('row%02d'%i):[i] for i in range(24)}
    for d in range(12):grouped['doc%02d'%(d+1)]=[2*d,2*d+1]
    grouped.update(panel1=list(range(12)),panel2=list(range(12,24)),pooled=list(range(24)))
    assert set(grouped)==set(report['units'])
    for unit,idx in grouped.items():
        rec=report['units'][unit]; assert rec['rows']==idx; den=rec['units_per_nat']
        S=[[None if a==t else sum(row_values[i][t][a] for i in idx)*den/len(idx) for a in range(n)] for t in range(n)]
        assert all(q is None or q.denominator==1 for rr in S for q in rr)
        S=[[None if q is None else int(q) for q in row] for row in S]
        contrasts={}
        for tmask in range(all_+1):
            free=M[all_^tmask]; teachers=M[tmask]
            contrasts[tmask] = {(a,b):max((S[t][a]-S[t][b] for t in teachers),default=0) for a in free for b in free}
        for role,(tp,ap) in pool.items():
            group=rec['roles'][role]; groups={key:{'max':None,**{k:0 for k in row if k!='max_gap'}} for key,row in group.items()}
            for c in range(1,all_+1):
                if c&~tp:continue
                v={}; bmax={}
                for d in menus:
                    if d&~ap:continue
                    allowed=c&~d; E=contrasts[allowed]; A=M[d]
                    v[d] = min(max(E[a,b] for b in A) for a in A) if allowed else 0
                    if len(A)==2:
                        bmax[d]=v[d]
                        continue
                    i,j=A[:2]; tails=(d^(1<<i),d^(1<<j),(1<<i)|(1<<j))
                    bmax[d]=max(bmax[x] for x in tails)
                    if not allowed:continue
                    b,f=bmax[d],v[d]; checked+=1
                    bump(groups['local_overlapping' if c&d else 'local_disjoint'],b,f,den)
                    if not c&d and len(M[c])==len(A)==3:
                        bump(groups['local_3by3'],b,f,den)
                        if c&ref:bump(groups['local_3by3_ref_teacher'],b,f,den)
                    if b<f:
                        assert pos[unit,role].pop((c,d))==(b,f); positive_count+=1
                    if (f-b)*5000>=den:
                        u,vv,w=cert[unit,role].pop((c,d));assert (u,vv)==(b,f);certificate_count+=1
                        ps={p for p in menus if len(M[p])==2 and (p&d)==p}; assert ps=={x[0] for x in w['pairs']} and len(w['pairs'])==len(ps)
                        for pair,act,bound in w['pairs']:
                            assert act in M[pair] and bound==v[pair]<=b
                            assert max((max(S[t][act]-S[t][alt] for alt in M[pair]) for t in M[c&~pair]),default=0)==bound
                        assert {x[0] for x in w['full_actions']}==set(A) and len(w['full_actions'])==len(A)
                        for act,t,alt,loss in w['full_actions']:
                            assert t in M[allowed] and act in A and alt in A and S[t][act]-S[t][alt]==loss>=f
                pair,full,b,f=whole[unit,role].pop(c);cell_count+=1
                assert len(M[pair])==2 and b==v[pair]==max(v[d] for d in v if len(M[d])==2)
                assert f==v[full]==max(v.values())==max(v[d] for d in v if len(M[d])<=(3 if role=='original7' else 4))
                bump(groups['whole'],b,f,den)
            for key,g in groups.items():
                old=group[key]
                assert all(g[k]==v for k,v in old.items() if k!='max_gap')
                assert g['max']==(old['max_gap'][4] if old['max_gap'] else None)
    assert not any(pos.values()) and not any(cert.values()) and not any(whole.values())
    return dict(verified_units=len(grouped),cell_worst_values=cell_count,local_catalogues=checked,all_positive_subcatalogues=positive_count,all_material_certificates=certificate_count,score_ledger_sha256=report['source_sha256'],summary_sha256=sha(folder/'menu-results.json'))


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    result=check(folder)
    print(json.dumps(result,indent=2))

