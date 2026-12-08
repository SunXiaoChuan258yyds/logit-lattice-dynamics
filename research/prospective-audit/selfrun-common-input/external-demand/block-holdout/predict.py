"""Buyer for the registered two public panels. Inputs are recorded first messages and candidate arrays."""
from fractions import Fraction as F
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import sys
import time

from plan import HERE,RAW,ROOT,PUBLIC,NAMES,MENUS,V,freeze,read
CONF=PUBLIC/"native-sufficiency/count-confidence"
sys.path.insert(0,str(CONF))
from reader import AuditedInputs,kernel,np,open_record
from certificate import GAMMA,guard,interval,row_stats

FAMILY=96
def as_fraction(value):
    return F(int(value["numerator"]),int(value["denominator"]))

def indexes():
    plan=read(HERE/"draw.json")
    public=read(HERE/"public-panel.json")["choices"]
    signed={}
    for name in NAMES:
        manifest=read(HERE/"forwards"/(name+".json"))
        assert manifest["weight_sha256"]==plan["weights"][name]["sha256"] and manifest["seal_commit"]=="d59a753"
        for entry in manifest["arrays"]:
            if entry["chunk"] in plan["blocks"]:
                assert entry["positions"]==plan["frames"][str(entry["chunk"])]["positions"]
                signed[name,entry["chunk"]]=entry
    return plan,public,signed

def filename(name,c):
    return RAW/"candidates"/name/f"{c}.npy"

def candidates(names,c,signed,charge):
    arrays={}
    for name in names:
        rec=signed[name,c];path=filename(name,c);blob=path.read_bytes()
        charge["candidate_bytes"]+=len(blob);charge["candidate_opens"]+=1
        assert path.name==rec["file"] and len(blob)==rec["bytes"] and sha256(blob).hexdigest()==rec["sha256"]
        arr=np.load(BytesIO(blob),allow_pickle=False)
        assert arr.shape==(32,V) and arr.dtype=="<f4"
        arrays[name]=arr
    return arrays

def meter():
    return dict(candidate_bytes=0,candidate_opens=0,teacher_bytes=0,teacher_opens=0)

def count_session(c,positions,source,menu_indices,public,arrays,norm,charge):
    rows,v,end,info=open_record(HERE/"messages"/f"{c}.qcert")
    charge["teacher_bytes"]+=info["bytes"];charge["teacher_opens"]+=1
    assert v==V and set(rows)=={(c,j) for j in positions} and all(x[1]==source for x in rows.values())
    n=len(positions)
    result={}
    for idx in menu_indices:
        menu=MENUS[idx];contrasts={}
        for a,b in combinations(menu,2):
            obs=[row_stats(arrays[a][i],arrays[b][i],rows[c,j],v,end,norm) for i,j in enumerate(positions)]
            point=sum(stats["vocabulary_mean"][0] for stats,_,_ in obs)/n
            w=sum(stats["vocabulary_mean"][1] for stats,_,_ in obs)
            eps=sum(r+guard(n+2)*s for _,r,s in obs)/n
            ci=interval(point,w,eps,n,FAMILY)
            contrasts[a,b]=(point,as_fraction(ci["lower"]),as_fraction(ci["upper"]),eps)
        relative={menu[0]:F(0)}
        for name in menu[1:]:relative[name]=-contrasts[menu[0],name][0]
        assert all(relative[a]-relative[b]==point for (a,b),(point,_,_,_) in contrasts.items())
        choice=min(menu,key=lambda k:(relative[k],k));baseline=public[idx]
        def upper_against(other):
            if other==choice:return F(0)
            return contrasts[choice,other][2] if (choice,other) in contrasts else -contrasts[other,choice][1]
        worst=max(upper_against(k) for k in menu if k!=choice)
        allowed=info["bytes"]<=512*1024
        switch=allowed and choice!=baseline and worst<GAMMA and upper_against(baseline)<-GAMMA
        result[str(idx)]=dict(menu=list(menu),public=baseline,point_choice=choice,strict=allowed and worst<0,
                              gamma=allowed and worst<GAMMA,upper_against_public=str(upper_against(baseline)),
                              upper_worst_opponent=str(worst),operational=choice if switch else baseline,
                              decision="switch" if switch else "agreement" if baseline==choice else "withheld",
                              cache_under_cap=allowed,pairs={a+"/"+b:dict(point=str(point),lo=str(lo),hi=str(hi),machine=str(e))
                                    for (a,b),(point,lo,hi,e) in contrasts.items()})
    return result

def buyer():
    audit=AuditedInputs();audit.extensions.update({".exact",".partial",".gguf",".ndjson"})
    audit.allowed={p.resolve() for p in [HERE/"draw.json",HERE/"public-panel.json",*(HERE/"forwards"/(n+".json") for n in NAMES)]}
    plan,public,signed=indexes()
    for c in plan["blocks"]:
        audit.allowed.add((HERE/"messages"/f"{c}.qcert").resolve())
        audit.allowed.update(filename(name,c).resolve() for name in NAMES)
    answers={};cs=meter()
    with kernel() as (_,norm,meta):
        for c in plan["blocks"]:
            positions=plan["frames"][str(c)]["positions"]
            arrays=candidates(NAMES,c,signed,cs)
            answers[str(c)]=count_session(c,positions,plan["teacher"]["sha256"],range(4),public,arrays,norm,cs)
            print("completed block",c,flush=True)
    assert audit.seen==audit.allowed
    return dict(protocol="d263a65",draw_commit="5d71471",record_and_baseline_commit="d59a753",
                family=FAMILY,alpha=".05",gamma="1/10000",scope="Each published interval describes A minus B.",
                blocks=answers,charge=cs,allowed_study_inputs=audit.record(),runtime=meta)

if __name__=="__main__":
    out=buyer()
    destination=HERE/"predictions.json"
    if destination.exists():
        # No additional reads of study inputs are allowed after the audit; a previous prediction is immutable.
        print("Replayed against the same inputs; checking by an external verifier is required.")
        raise SystemExit(0)
    freeze(destination,out)
