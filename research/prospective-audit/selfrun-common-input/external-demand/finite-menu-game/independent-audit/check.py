"""Independent exact replay of the already public chunk-147 game; reads no held-out file."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
from math import comb
from pathlib import Path
import ast
import gzip
import json
import struct

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/"reachable-heads-dec"
Q=10**12
N=7
FULL=(1<<N)-1
T=range(N)


def members(mask):
    return [a for a in T if mask>>a&1]


def set_partitions(k):
    # Restricted-growth strings enumerate unlabeled partitions without mask recursion.
    for labels in product(range(k),repeat=N-1):
        sequence=(0,)+labels
        if (max(sequence)==k-1 and
            all(sequence[i]<=max(sequence[:i])+1 for i in range(1,N))):
            yield tuple(sum(1<<i for i in T if sequence[i]==c) for c in range(k))


def costs():
    f=json.loads((OLD/"finite.json").read_bytes())
    raw=gzip.decompress((OLD/"native-kld.npy.gz").read_bytes())
    assert raw[:8]==b"\x93NUMPY\1\0"
    start=10+int.from_bytes(raw[8:10],"little")
    assert ast.literal_eval(raw[10:start].decode().strip())==dict(descr="<f8",fortran_order=False,shape=(383,7,7))
    records=list(struct.iter_unpack("<49d",raw[start:]))
    assert len(records)==383
    u=f["score_units_per_nat"]
    v=f["score_integer_numerators"]
    assert all(sum(F(x[7*t+a]) for x in records)/383==F(v[t][a],u) for t in T for a in T)
    return v,u,f["names"]


def default_action(c,m,v):
    teachers=members(c&~m)
    actions=members(m)
    # Compare raw score vectors; subtracting each teacher's minimum does not affect domination.
    vectors={a:tuple(v[t][a] for t in teachers) for a in actions}
    for a in actions:
        if not any(b!=a and all(x<=y for x,y in zip(vectors[b],vectors[a])) and
                   (vectors[b]!=vectors[a] or b<a) for b in actions):
            return a
    raise AssertionError("no minimum")


def exact_risk(k,cert,v,u,menus):
    allparts=list(set_partitions(k))
    assert len(allparts)==[1,63,301][k-1]
    adversary={(t,m):w for t,m,w in cert["adversary"]}
    assert len(adversary)==len(cert["adversary"]) and all(m in menus and t in members(FULL^m) and type(w)==int and w>0 for (t,m),w in adversary.items())
    assert sum(adversary.values())==Q
    gap={(t,m,a):v[t][a]-min(v[t][b] for b in members(m))
         for m in menus for t in members(FULL^m) for a in members(m)}
    # Each deterministic partition incurs the sum of conditional Bayes risks over cells and menus.
    bycell={}
    for cell in range(1,FULL+1):
        active=Counter()
        for (t,m),w in adversary.items():
            if cell>>t&1:
                for a in members(m):
                    active[m,a]+=w*gap[t,m,a]
        bycell[cell]=sum(min(active[m,a] for a in members(m)) for m in {m for m,a in active})
    lower=F(min(sum(bycell[c] for c in partition) for partition in allparts),Q*u)
    assert len({tuple(p) for p,w in cert["partitions"]})==len(cert["partitions"])
    assert sum(w for p,w in cert["partitions"])==Q
    decoder={}
    for c,m,ap in cert["conditional"]:
        assert (c,m) not in decoder and len(dict(ap))==len(ap) and sum(w for a,w in ap)==Q
        assert all(a in members(m) and type(w)==int and w>0 for a,w in ap)
        decoder[c,m]=dict(ap)
    risk=Counter()
    for p,w in cert["partitions"]:
        assert tuple(p) in allparts and type(w)==int and w>0
        for t in T:
            cell,=[c for c in p if c>>t&1]
            for m in menus:
                if m>>t&1:
                    continue
                actions=decoder.get((cell,m))
                if actions is None:
                    actions={default_action(cell,m,v):Q}
                risk[t,m]+=w*sum(count*gap[t,m,a] for a,count in actions.items())
    assert len(risk)==399
    upper=F(max(risk.values()),u*Q*Q)
    assert lower==F(cert["lower"]) and upper==F(cert["upper"]) and lower<=upper
    return dict(messages=k,partitions=len(allparts),support=len(cert["partitions"]),
                lower=str(lower),upper=str(upper),width=float(upper-lower),nat=float((upper+lower)/2))


def sampling():
    population,sample=370,16
    den=comb(population,sample)
    accepts={k:[] for k in range(sample+1)}
    worst=F(1)
    for good in range(population+1):
        weights={k:comb(good,k)*comb(population-good,sample-k)
                 for k in range(max(0,sample-population+good),min(good,sample)+1)}
        accepted=0
        for k,count in weights.items():
            if min(sum(v for i,v in weights.items() if i<=k),sum(v for i,v in weights.items() if i>=k))*40>=den:
                accepts[k].append(good)
                accepted+=count
        worst=min(worst,F(accepted,den))
    # Inspect the frozen function without loading/importing any cross-score program or data.
    src=ast.parse((ROOT/"transfer.py").read_text(encoding="utf8"))
    function,=[node for node in src.body if isinstance(node,ast.FunctionDef) and node.name=="hypergeom"]
    env={"comb":comb}
    exec(compile(ast.Module(body=[function],type_ignores=[]),"<registered hypergeom>","exec"),env)
    assert all(list(range(min(s),max(s)+1))==s and env["hypergeom"](k)==[min(s),max(s)] for k,s in accepts.items())
    return dict(population=population,sample=sample,min_design_coverage=float(worst),all_pass_interval=[min(accepts[16]),max(accepts[16])])


def main():
    v,u,names=costs()
    menus=[m for m in range(FULL) if m.bit_count()>=2]
    source=json.loads((ROOT/"certificate.json").read_bytes())
    assert source["input_sha256"]==sha256((OLD/"finite.json").read_bytes()).hexdigest()
    randomized=[exact_risk(c["messages"],c,v,u,menus) for c in source["bounds"]]
    deterministic={}
    for cell in range(1,FULL+1):
        available=[m for m in menus if cell&~m]
        deterministic[cell]=max(min(max(v[t][a]-min(v[t][b] for b in members(m)) for t in members(cell&~m))
                                    for a in members(m)) for m in available)
    det_values={k:str(F(min(max(deterministic[c] for c in p) for p in set_partitions(k)),u)) for k in range(1,5)}
    code=json.loads((OLD/"code.json").read_bytes())
    cases=ties=differences=0
    for t in T:
        label=code["labels"][names[t]]["two_bit_message"]
        ranked=[names.index(x) for x in code["decoder_preference_orders"][str(label)]]
        cell=next(g for g in code["groups"] if names[t] in g)
        for m in menus:
            if m>>t&1:
                continue
            offers=members(m)
            eligible=[names.index(n) for n in cell if names.index(n) not in offers]
            best=min(v[t][a] for a in offers)
            ties+=sum(v[t][a]==best for a in offers)>1
            public=min(offers,key=lambda a:(v[t][a],a))
            frozen=min(offers,key=lambda a:(max(v[i][a]-min(v[i][b] for b in offers) for i in eligible),a))
            stored=next(a for a in ranked if m>>a&1)
            differences+=not(public==frozen==stored)
            cases+=1
    assert (cases,ties,differences)==(399,0,0)
    binary=[]
    for a,b in combinations(T,2):
        gaps=[v[t][a]-v[t][b] for t in T if t not in (a,b)]
        x,y=max(0,max(gaps)),max(0,-min(gaps))
        # No-message minimax regret for just this fixed binary query, allowing reader randomization.
        val=F(x*y,(x+y)*u) if x+y else F(0)
        binary.append((val,(names[a],names[b])))
    print(json.dumps(dict(input_sha256=source["input_sha256"],rows=383,nonself_menus=len(menus),
                          pairs=399,randomized=randomized,deterministic=det_values,
                          fixed_binary_zero_risk=sum(val==0 for val,_ in binary),fixed_binary_menus=21,
                          worst_fixed_binary={"menu":max(binary)[1],"randomized_zero_message_risk":str(max(binary)[0])},
                          public_identity_old_ranking={"compared":cases,"ties":ties,"action_differences":differences},
                          six_offer_zero_message_identifies_teacher=7,coverage=sampling()),indent=2))


if __name__=="__main__":
    main()

