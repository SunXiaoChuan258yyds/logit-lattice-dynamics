"""Independent direct replay using restricted-growth set partitions and Cartesian (teacher,menu) lists."""
import ast
from fractions import Fraction as F
from functools import lru_cache
import gzip
import json
from itertools import combinations
from math import lcm
from pathlib import Path
import struct

HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def means(data):
    u=[sum(map(F,col))/len(data) for col in zip(*data)]
    scale=lcm(*(v.denominator for v in u));return [[int(v*scale) for v in u[r:r+7]] for r in range(0,49,7)],scale
def partitions():
    def assign(seq):
        if len(seq)==7:
            yield tuple(sum(1<<i for i,num in enumerate(seq) if num==c) for c in range(max(seq)+1));return
        for new in range(max(seq)+2):yield from assign(seq+[new])
    return list(assign([0]))
def run():
    fit=read(HERE/"train.json");result=read(HERE/"results.json")
    old=HERE.parent.parent/"reachable-heads-dec"
    npy=gzip.decompress((old/"native-kld.npy.gz").read_bytes());h,=struct.unpack_from("<H",npy,8)
    assert ast.literal_eval(npy[10:10+h].decode("ascii"))["shape"]==(383,7,7)
    allrows=list(struct.iter_unpack("<49d",npy[10+h:]));seven=range(7)
    eligible=[(t,menu) for t in seven for k in range(2,7) for menu in combinations([a for a in seven if a!=t],k)]
    assert len(eligible)==399
    menus=sorted(set(m for t,m in eligible))
    def fit_table(tab):
        gap={(t,m,a):tab[t][a]-min(tab[t][j] for j in m) for t,m in eligible for a in m}
        actions={};cost={}
        for mask in range(1,128):
            peak=0
            for menu in menus:
                teachers=[t for t in seven if (mask>>t)&1 and t not in menu]
                if not teachers:continue
                regret,action=min((max(gap[t,menu,a] for t in teachers),a) for a in menu)
                actions[mask,menu]=action;peak=max(peak,regret)
            cost[mask]=peak
        return actions,cost,gap
    tr,unit=means([allrows[j-384] for j in fit["positions"]]);act,cost,_=fit_table(tr)
    p=partitions();assert len(p)==len(set(p))==877
    for k,row in enumerate(fit["all_exhaustive_optima"],1):
        ranked=[(max(cost[c] for c in part),part) for part in p if len(part)==k]
        best,winner=min(ranked)
        assert row["worst"]==str(F(best,unit)) and row["best_cells"]==list(winner) and row["tie_count"]==sum(v==best for v,_ in ranked)
    full,u=means(allrows);old_actions,_,_=fit_table(full)
    newpart=fit["minimum"]["best_cells"];oldpart=fit["published_encoder"]
    for c in newpart:
        assert all(int(a)==act[c,tuple(i for i in seven if int(m)>>i&1)] for m,a in fit["frozen_reader"][str(c)].items())
    checks=0
    for block in result["blocks"]:
        raw=gzip.decompress((HERE.parent/"cross-ledger"/f"{block['block']}.f64.gz").read_bytes());tab,scale=means(list(struct.iter_unpack("<49d",raw)))
        opt,_,gaps=fit_table(tab)
        for lab,part,policy in [("matched_frozen",newpart,act),("matched_conditional_oracle",newpart,opt),
                               ("published_frozen",oldpart,old_actions),("published_conditional_oracle",oldpart,opt),
                               ("published_cells_matched_actions",oldpart,act)]:
            assignment={t:next(c for c in part if c&(1<<t)) for t in seven}
            outcomes=[(gaps[t,m,policy[assignment[t],m]],t,sum(1<<j for j in m),policy[assignment[t],m]) for t,m in eligible]
            val,t,m,a=min(outcomes,key=lambda r:(-r[0],r[1:]))
            rr=block[lab];names=result["roster"]
            assert F(rr["worst"])==F(val,scale) and rr["teacher"]==names[t] and rr["chosen"]==names[a]
            assert rr["menu"]==[names[i] for i in seven if m>>i&1] and rr["pass_threshold"]==(val*10000<=scale)
            checks+=len(outcomes)
    print(f"877 partitions, {checks} held-out policy/input cases, 80 block maxima and witnesses verified.")
if __name__=="__main__":run()
