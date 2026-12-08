"""Exact finite-class optimization on the saved outward row contrast enclosures."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
WORLDS=("source","ddd-dug","ugd-udg")
MODES=("position","document_independent_rows","document_intact")
GAMMA=F(1,10000)


def number(x,side):
    y=float(x)
    if side==0 and F(y)>x:return math.nextafter(y,-math.inf)
    if side==1 and F(y)<x:return math.nextafter(y,math.inf)
    return y


def interval(pair):
    return [number(x,i) for i,x in enumerate(pair)]


def directed(contrasts,a,b):
    if a<=b:
        return [[(F(lo),F(hi)) for lo,hi in contrasts[w][a+"/"+b]] for w in WORLDS]
    return [[(-F(hi),-F(lo)) for lo,hi in contrasts[w][b+"/"+a]] for w in WORLDS]


def groups(n,mode):
    stride=1 if mode=="position" else 2
    return [list(range(i,i+stride)) for i in range(0,n,stride)]


def best_block(z,ix,mode):
    if mode=="document_intact":
        opts=[(w,)*len(ix) for w in range(3)]
    else:
        opts=product(range(3),repeat=len(ix))
    # Source is index zero. Prefer leaving positions intact on tied scores.
    return max(((sum(z[w][i] for i,w in zip(ix,opt,strict=True)),tuple(opt)) for opt in opts),
               key=lambda t:(t[0],-sum(w!=0 for w in t[1]),tuple(-w for w in t[1])))


def optimize(z,mode):
    n=len(z[0])
    blocks=groups(n,mode)
    base=sum(z[0])
    gains=[]
    for group_idx,ix in enumerate(blocks):
        val,assigned=best_block(z,ix,mode)
        gains.append((val-sum(z[0][i] for i in ix),group_idx,assigned))
    gains.sort(key=lambda item:(-item[0],item[1]))
    result=[]
    assignment=[0]*n
    value=base
    for m in range(len(gains)+1):
        if m:
            delta,j,t=gains[m-1]
            if delta>0:
                value+=delta
                for i,w in zip(blocks[j],t,strict=True):assignment[i]=w
        assert value==sum(z[w][i] for i,w in enumerate(assignment))
        result.append((value/n,tuple(assignment)))
    # A second recurrence assigns blocks in original order with a remaining
    # budget and enumerates the full local Cartesian set of physical rows.
    dp=[F(0)]+[None]*len(blocks)
    for ix in blocks:
        new=[None]*len(dp)
        for t in product(range(3),repeat=len(ix)):
            if mode=="document_intact" and len(set(t))!=1:continue
            cost=int(any(t))
            v=sum(z[w][i] for i,w in zip(ix,t,strict=True))
            for j,old in enumerate(dp):
                if old is None or j+cost>=len(dp):continue
                prev=new[j+cost]
                new[j+cost]=old+v if prev is None else max(prev,old+v)
        dp=new
    assert all(max(dp[:i+1])/n==pair[0] for i,pair in enumerate(result))
    return result


def check_small():
    z=[[F(3),F(0),F(-2),F(5)],[F(8),F(-3),F(6),F(4)],[F(1),F(7),F(3),F(9)]]
    for mode in MODES:
        found=optimize(z,mode)
        for m,(score,_) in enumerate(found):
            possible=[]
            for t in product(range(3),repeat=4):
                if mode=="position":
                    c=sum(w!=0 for w in t)
                else:
                    if mode=="document_intact" and (t[0]!=t[1] or t[2]!=t[3]):continue
                    c=int(any(t[:2]))+int(any(t[2:]))
                if c<=m:possible.append(sum(z[w][i] for i,w in enumerate(t))/4)
            assert max(possible)==score


def menu_regrets(contrasts,names,assignment):
    result={}
    for a in names:
        intervals=[(F(0),F(0))]
        for b in names:
            if b==a:continue
            matrix=directed(contrasts,a,b)
            intervals.append(tuple(sum(matrix[w][i][s] for i,w in enumerate(assignment))/len(assignment)
                                   for s in range(2)))
        result[a]=tuple(max(x[s] for x in intervals) for s in range(2))
    return result


def eligible(regrets):
    assert all(hi<=GAMMA or lo>GAMMA for lo,hi in regrets.values())
    return sorted(a for a,(_,hi) in regrets.items() if hi<=GAMMA)


def run(source):
    check_small()
    payload=source.read_bytes()
    data=json.loads(payload)
    assert data["indices"]==list(range(12,24)) and len(data["documents"])==6 and len(data["menus"])==8
    for k,h in data["prior_sha256"].items():
        assert sha256((HERE.parent/k).read_bytes()).hexdigest()==h
    physical=json.loads((HERE.parent/"verified.json").read_bytes())
    assert physical["physical_replay"] and physical["world_sha256"]==data["world_sha256"]
    result={}
    zero=(0,)*12
    for menu,order in data["menus"].items():
        names=menu.split("/")
        a=order[0]
        origin=menu_regrets(data["contrasts"],names,zero)
        source_eligible=eligible(origin)
        assert origin[a]==(F(0),F(0))
        menu_out=dict(source_winner=a,source_eligible=source_eligible,modes={})
        for mode in MODES:
            curves={}
            for b in names:
                if a==b:continue
                values=directed(data["contrasts"],a,b)
                curves[b]=[optimize([[x[s] for x in world] for world in values],mode) for s in range(2)]
            points=[]
            all_bounds=[]
            for m in range(len(next(iter(curves.values()))[0])):
                rivals={b:[v[0][m][0],v[1][m][0]] for b,v in curves.items()}
                rival=max(rivals,key=lambda b:(rivals[b][0],b))
                lo=max(F(0),rivals[rival][0])
                hi=max(F(0),max(x[1] for x in rivals.values()))
                chosen=curves[rival][0][m][1] if lo>0 else zero
                all_bounds.append((lo,hi))
                points.append(dict(m=m,regret=interval((lo,hi)),rival=rival,
                                   signed_pairwise={b:interval(v) for b,v in rivals.items()},
                                   assignment=list(chosen)))
            possible=next((n for n,p in enumerate(all_bounds) if p[1]>GAMMA),None)
            definite=next((n for n,p in enumerate(all_bounds) if p[0]>GAMMA),None)
            crossing=dict(first_possible=possible,first_proved=definite)
            if definite is not None:
                best=points[definite]
                sel=best["assignment"]
                regrets=menu_regrets(data["contrasts"],names,sel)
                actions=eligible(regrets)
                assert regrets[a][0]>GAMMA
                changed=[i for i,w in enumerate(sel) if data["row_hashes"][WORLDS[w]][i]!=data["row_hashes"]["source"][i]]
                changed_docs=sorted({data["documents"][i//2] for i in changed})
                if possible==definite:
                    assert definite==(len(changed) if mode=="position" else len(changed_docs))
                crossing.update(assignment=sel,changed_rows=[data["indices"][i] for i in changed],
                                changed_documents=changed_docs,attained_regret={x:interval(y) for x,y in regrets.items()},
                                eligible=actions,disjoint=not bool(set(actions)&set(source_eligible)),
                                above_margin_lower=number(all_bounds[definite][0]-GAMMA,0))
                if definite:
                    crossing["previous_below_margin_lower"]=number(GAMMA-all_bounds[definite-1][1],0)
            menu_out["modes"][mode]=dict(curve=points,crossing=crossing)
        result[menu]=menu_out
    return dict(row_artifact_sha256=sha256(payload).hexdigest(),worlds=list(WORLDS),
                documents=data["documents"],indices=data["indices"],gamma="1/10000",menus=result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows",type=Path,default=HERE/"rows.json")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    data=run(args.rows)
    if args.out:
        blob=(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
        if args.out.exists():assert blob==args.out.read_bytes()
        else:
            with args.out.open("xb") as stream:stream.write(blob)
    for k,meta in data["menus"].items():
        print(k,*(meta["modes"][m]["crossing"]["first_proved"] for m in MODES))
