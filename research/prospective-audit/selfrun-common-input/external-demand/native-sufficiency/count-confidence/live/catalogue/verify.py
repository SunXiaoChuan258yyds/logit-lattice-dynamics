"""Verify all simultaneous contrast intervals, recommendations and native outcomes without model libraries."""
import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from math import isqrt
from pathlib import Path

HERE=Path(__file__).resolve().parent
CROSS=HERE.parents[3]/"cross-evaluator"
GAMMA=F(1,10000)
Q=310400


def read(path):
    return json.loads(path.read_bytes())


def f(entry):
    x=F(int(entry["numerator"]),int(entry["denominator"]))
    assert float(x)==entry["value"]
    return x


def number(v):
    return dict(numerator=str(v.numerator),denominator=str(v.denominator),value=float(v))


def upper_ln(positive):
    def atanh_top(x):
        t=(x-1)/(x+1)
        return 2*(sum(t**k/k for k in range(1,64,2))+t**65/(65*(1-t**2)))
    powers=positive.bit_length()-1
    return powers*atanh_top(F(2))+atanh_top(F(positive,2**powers))


def expected_radius(norm2,n):
    s=norm2*upper_ln(40*15)/(2*Q**2)
    if not s:return F(0)
    grid=10**18
    return F(isqrt(s.numerator*grid**2//s.denominator)+1,grid*n)


def check():
    receipt=HERE/"buyer.json";buyer=read(receipt)
    names=sorted(buyer["bindings"])
    msg=(HERE.parent/"first.qcert").read_bytes()
    source=read(HERE.parent/"write.json")
    assert len(msg)==917536==buyer["bytes"]==source["bytes"]
    assert msg[:8]==b"QCERT001" and sha256(msg[:-32]).digest()==msg[-32:]
    assert buyer["first_qcert_sha256"]==source["sha256"]==sha256(msg).hexdigest()
    expected_names=["bartowski","naive","target","target-B","target-U","unsloth"]
    assert names==expected_names and buyer["family"]==15 and buyer["center"]=="vocabulary_mean"
    inputs=buyer["audited_study_inputs"];assert len(inputs)==13 and not any("/scores/" in n or "/packets/" in n for n in inputs)
    assert all(any(n.endswith(f"/candidate-rows/{name}/147.npy") for n in inputs) for name in names)
    assert all(any(n.endswith(f"/forwards/{name}.json") for n in inputs) for name in names)
    native={};targets=None;scores={n:f(x) for n,x in buyer["additive_scores"].items()}
    for name in names:
        binding=buyer["bindings"][name]
        cap=read(CROSS/"forwards"/(name+".json"))
        ar,=[x for x in cap["arrays"] if x["chunk"]==147]
        assert ar["sha256"]==binding["candidate_sha256"] and cap["weight"]["sha256"]==binding["gguf_sha256"]
        r=read(CROSS/"scores"/(name+".json"))
        rows=sorted((row for row in r["rows"] if row["chunk"]==147),key=lambda row:row["position"])
        assert [row["position"] for row in rows]==list(range(384,767))==ar["positions"]
        labels=[row["target"] for row in rows]
        if targets is not None:assert labels==targets
        targets=labels;native[name]=sum(F(row["kld"]) for row in rows)/383
    pairs={};bounds={};pair_misses=[]
    for a,b in combinations(names,2):
        k=a+"/"+b
        d=buyer["pairs"][k]
        point=f(d["estimate"]);lo=f(d["lower"]);hi=f(d["upper"])
        noise=expected_radius(f(d["sum_squared_coefficients"]),383)
        guard=f(d["machine_guard"])
        assert point==scores[a]-scores[b] and noise==f(d["sampling_radius"]) and guard>=0
        assert (lo,hi)==(point-noise-guard,point+noise+guard)
        g=native[a]-native[b]
        bounds[a,b]=(lo,hi);bounds[b,a]=(-hi,-lo)
        if not lo<=g<=hi:pair_misses.append(k)
        pairs[k]=dict(native=number(g),covered=lo<=g<=hi,point_correct=(point>0)==(g>0),
                      absolute_native_gap=abs(float(g)),strict_sign=(lo>0 or hi<0))
    assert set(pairs)==set(buyer["pairs"]) and len(pairs)==15
    menus=[];unresolved=[];strict_fail=[];misses=[]
    expected=[list(s) for k in range(1,7) for s in combinations(names,k)]
    assert expected==[r["menu"] for r in buyer["menus"]]
    for row in buyer["menus"]:
        s=row["menu"]
        chosen=min(s,key=lambda n:(scores[n],n))
        assert chosen==row["selected"]
        upper={n:bounds[chosen,n][1] for n in s if n!=chosen}
        worst=max([F(0),*upper.values()]); strict=all(x<0 for x in upper.values())
        assert row["strict"]==strict and row["gamma"]==(worst<=GAMMA)
        assert upper=={k:f(v) for k,v in row["opponent_upper"].items()} and f(row["excess_upper"])==worst
        native_choice=min(s,key=lambda n:(native[n],n))
        regret=native[chosen]-native[native_choice]
        actual_unique=all(native[chosen]<native[n] for n in s if n!=chosen)
        complete=all(native[chosen]-native[n]<=val for n,val in upper.items())
        failures=[]
        if regret>worst:failures.append("actual excess exceeds upper")
        if strict and not actual_unique:failures.append("false strict winner")
        if row["gamma"] and regret>GAMMA:failures.append("false tolerance release")
        if not complete:failures.append("pair upper missed")
        if failures:misses.append(s)
        if not strict:strict_fail.append(s)
        if not row["gamma"]:unresolved.append(s)
        menus.append(dict(menu=s,selected=chosen,native_argmin=native_choice,point_optimal=regret==0,strict=strict,
                          gamma=row["gamma"],native_excess=number(regret),excess_upper=number(worst),failures=failures))
    def aggregate(rows):
        return dict(menus=len(rows),strict=sum(r["strict"] for r in rows),gamma=sum(r["gamma"] for r in rows),
               point_optimal=sum(r["point_optimal"] for r in rows),max_native_excess=max(r["native_excess"]["value"] for r in rows),
               max_excess_upper=max(r["excess_upper"]["value"] for r in rows))
    return dict(buyer_sha256=sha256(receipt.read_bytes()).hexdigest(),pair_coverage=15-len(pair_misses),
                pair_misses=pair_misses,pair_results=pairs,native_scores={n:number(x) for n,x in native.items()},
                counts=aggregate(menus),nontrivial=aggregate([r for r in menus if len(r["menu"])>1]),
                by_size={str(k):aggregate([r for r in menus if len(r["menu"])==k]) for k in range(1,7)},
                point_ties=sum(d["estimate"]["value"]==0 for d in buyer["pairs"].values()),
                strict_unresolved=strict_fail,gamma_unresolved=unresolved,native_validation_failures=misses,menus=menus)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--record",action="store_true")
    record=a.parse_args().record
    result=check();p=HERE/"verification.json"
    if record:
        with p.open("xb") as out:out.write((json.dumps(result,indent=2)+"\n").encode())
    else:assert result==read(p)
    print("pair coverage",result["pair_coverage"],"counts",result["counts"],"nontrivial",result["nontrivial"])
