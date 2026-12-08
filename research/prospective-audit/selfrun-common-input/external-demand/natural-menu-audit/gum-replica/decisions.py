"""Exact finite decisions and primal/dual randomized reader certificates, from native hex only."""
from fractions import Fraction as Q
from itertools import combinations
import csv
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
GAMMA=Q(57,5000)
C=('control','rom','unsloth');D=('artemis','importance','static')


def squeeze(A,b):
    m=[list(map(Q,row))+[Q(v)] for row,v in zip(A,b)]; n=len(m)
    for i in range(n):
        j=next((j for j in range(i,n) if m[j][i]),None)
        if j is None:return None
        m[i],m[j]=m[j],m[i]; u=m[i][i];m[i]=[v/u for v in m[i]]
        for k in range(n):
            if k!=i and m[k][i]:
                mult=m[k][i];m[k]=[x-mult*y for x,y in zip(m[k],m[i])]
    return [row[-1] for row in m]


def minmax_vertex(M):
    n=len(M[0]); constraints=[tuple(int(i==j) for i in range(n))+(0,) for j in range(n)]+[tuple(row)+(-1,) for row in M];best=None
    for active in combinations(constraints,n):
        sol=squeeze([[1]*n+[0],*active],[1]+[0]*n)
        if sol is None:continue
        x,v=sol[:-1],sol[-1]
        if min(x)<0 or any(sum(xi*q for xi,q in zip(x,row))>v for row in M):continue
        if best is None or v<best[0]:best=(v,x)
    assert best is not None
    return best


def game(t,d,S):
    m=[[S[a][x]-min(S[a][b] for b in d) for x in d] for a in t]
    v,x=minmax_vertex(m);n,u=minmax_vertex([[-q for q in row] for row in zip(*m)])
    assert v==-n and all(sum(p*q for p,q in zip(x,row))<=v for row in m) and all(sum(p*q for p,q in zip(u,col))>=v for col in zip(*m))
    return {'value':str(v),'decimal':float(v),'action_lottery':dict(zip(d,map(str,x))),'teacher_prior':dict(zip(t,map(str,u)))}


def rowset(rows,names):
    return {t:{a:sum(Q(float.fromhex(row['scores'][i][j])) for row in rows)/len(rows) for j,a in enumerate(names) if a!=t} for i,t in enumerate(names)}


def regret(d,S):
    eligible=[t for t in C if t not in d]
    mat={a:[(S[t][a]-min(S[t][b] for b in d),t,min(d,key=lambda b:S[t][b])) for t in eligible] for a in d}; w={a:max(v,default=(Q(0),None,None)) for a,v in mat.items()};v,action=min((val[0],a) for a,val in w.items());return v,action,w


def analysis(rows,names):
    S=rowset(rows,names); pairs={p:regret(p,S) for p in combinations(names,2)}
    def bounds(b,f):return {'B':str(b),'F':str(f),'delta':str(f-b),'B_decimal':float(b),'F_decimal':float(f),'delta_decimal':float(f-b),'cross_gamma':b<=GAMMA<f,'strict_interval':b<f}
    local_pairs=[z for z in pairs if set(z)<=set(D)]; b,_,_=max((pairs[z][0],z,pairs[z][1]) for z in local_pairs);f,choice,rejected=regret(D,S)
    rec={'restricted':bounds(b,f),'projected_pair_choices':{'/'.join(p):{'action':pairs[p][1],'worst':str(pairs[p][0])} for p in pairs},'rejected_candidates':{a:{'excess':str(v),'witness_teacher':t,'best':w} for a,(v,t,w) in rejected.items()},'minimax_action':choice}
    allmenus=[p for k in range(2,len(names)+1) for p in combinations(names,k) if set(C)-set(p)];full,dmax=max((regret(p,S)[0],p) for p in allmenus);pair,pm=max((q[0],p) for p,q in pairs.items());rec['whole']=dict(bounds(pair,full),max_menu=dmax,max_pair=pm)
    rec['mixed']={'full':game(C,D,S),'pairs':{'/'.join(p):game(C,p,S) for p in local_pairs}}
    rec['mixed']['max_pair']=str(max(Q(v['value']) for v in rec['mixed']['pairs'].values())); rec['mixed']['cross_gamma']=Q(rec['mixed']['max_pair'])<=GAMMA<Q(rec['mixed']['full']['value']);return rec


def groups(rows,which):
    if which=='gum':yield 'discovery','GUM_speech_austria',rows;return
    docs=list(dict.fromkeys(r['document'] for r in rows))
    for d in docs:yield 'document',d,[r for r in rows if r['document']==d]
    yield 'panel','all-24-documents',rows
    for r in rows:yield 'position',r['document']+'@'+str(r['position']),[r]


def main(root,which):
    data=json.loads((root/(which+'-native.json')).read_bytes());rows=[]; records=[]
    for level,key,group in groups(data['rows'],which):
        a=analysis(group,data['names']); record=dict(level=level,unit=key,title=group[0].get('title') if level in ('document','position') else None,positions=len(group),**a);records.append(record)
        rows.append({'level':level,'unit':key,'title':record['title'],'positions':len(group),'restricted_B':a['restricted']['B_decimal'],'restricted_F':a['restricted']['F_decimal'],'restricted_F_minus_B':a['restricted']['delta_decimal'],'restricted_crosses_gamma':a['restricted']['cross_gamma'],'unrestricted_B':a['whole']['B_decimal'],'unrestricted_F':a['whole']['F_decimal'],'unrestricted_F_minus_B':a['whole']['delta_decimal'],'unrestricted_crosses_gamma':a['whole']['cross_gamma'],'mixed_restricted_B':float(Q(a['mixed']['max_pair'])),'mixed_restricted_F':a['mixed']['full']['decimal']})
    summary={}
    for level in dict.fromkeys(r['level'] for r in records):
        rs=[r for r in records if r['level']==level];summary[level]={k:{'cross_gamma':sum(r[k]['cross_gamma'] for r in rs),'strict_interval':sum(r[k]['strict_interval'] for r in rs),'total':len(rs),'max_width':float(max(Q(r[k]['delta']) for r in rs))} for k in ('restricted','whole')}
    with (root/(which+'-all-units.csv')).open('w',encoding='utf-8',newline='') as fp:
        out=csv.DictWriter(fp,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
    result={'registration':data['registration'],'gamma':str(GAMMA),'teachers':C,'requested':D,'all_six':data['names'],'summary':summary,'units':records}
    (root/(which+'-decisions.json')).write_bytes((json.dumps(result,indent=2)+'\n').encode());print(json.dumps(summary),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[2]) if len(sys.argv)>2 else HERE,sys.argv[1])

