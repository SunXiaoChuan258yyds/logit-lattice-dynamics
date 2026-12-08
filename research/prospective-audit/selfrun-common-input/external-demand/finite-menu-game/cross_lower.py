"""Verify a randomized lower bound directly from pairs of genuine teachers on held-out blocks."""
from fractions import Fraction as F
from itertools import combinations
import json
from game import HERE
from transfer import ledgers,read,FAMILY


def run():
    names,unit,tables,_,order=ledgers()
    edges=[]
    for t,u in combinations(range(7),2):
        options=[]
        for b in order:
            s=tables[b]
            for a,d in combinations([j for j in range(7) if j not in (t,u)],2):
                x=s[t][a]-s[t][d]
                y=s[u][a]-s[u][d]
                if x*y<0:
                    options.append((F(unit,abs(x))+F(unit,abs(y)),b,a,d,x,y))
        mass,b,a,d,x,y=min(options)
        edges.append(dict(teachers=[names[t],names[u]],block=b,actions=[names[a],names[d]],
                          gaps=[str(F(x,unit)),str(F(y,unit))],mass=str(mass)))
    assert len(edges)==21
    def lower(group):
        terms=[F(e["mass"]) for e in edges if set(e["teachers"])<=set(group)]
        return F(1,sum(terms)) if terms else F(0)
    src=read(FAMILY/"weights.json")["models"]
    heads={}
    for name in names:
        rec=src[name];tensors=rec["selected_tensors"]
        key=tensors[rec["output_tensor"]]["sha256"],tensors["output_norm.weight"]["sha256"]
        heads.setdefault(key,[]).append(name)
    obj=dict(teacher_names=names,blocks=order,edges=edges,six_message_public_coin_lower=str(lower(names)),
             conditioned_head_groups=[dict(names=group,lower_with_one_fewer=str(lower(group))) for group in heads.values()])
    path=HERE/"cross-lower.json"
    blob=(json.dumps(obj,indent=2)+"\n").encode()
    if path.exists():assert path.read_bytes()==blob
    else:path.write_bytes(blob)
    print("Six-message lower bound",float(lower(names)))
    print("Head known",[(g,float(lower(g))) for g in heads.values()])


if __name__=="__main__":
    run()
