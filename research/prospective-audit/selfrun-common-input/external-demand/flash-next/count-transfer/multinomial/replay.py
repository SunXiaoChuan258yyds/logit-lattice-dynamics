"""Recompute all eleven requests, cap choices, physical file identities and hard-capped count comparators."""
from fractions import Fraction as F
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import struct

HERE=Path(__file__).resolve().parent
RATES=(310400,155200,77600)


def load(p):
    return json.loads(p.read_bytes())


def frac(x):
    v=F(int(x["numerator"]),int(x["denominator"]))
    assert x["value"]==float(v)
    return v


def close(x,y):
    return math.isclose(x,y,rel_tol=1e-12,abs_tol=2e-17)


def check_metrics(d,g,ds):
    assert len(ds)==128 and d["draws"]==ds and d["first"]["value"]==ds[0]
    assert d["limits"]==[sorted(ds)[k] for k in (3,124)] and d["ties"]==sum(y==0 for y in ds)
    assert sum(g*y<0 for y in ds)==d["strict_flips"]
    assert d["regret_over_gamma"]==sum((y>0)!=(g>0) for y in ds)*int(abs(g)>F(1,10000))
    assert close(sum(abs(y-float(g)) for y in ds)/128,d["mean_absolute_error"])


def verify():
    result=load(HERE/"results.json")
    physical=load(HERE/"verification.json")
    origin=sha256((HERE.parents[1]/"frame.json").read_bytes()).hexdigest()
    groups=load(HERE.parent/"results.json")["scopes"]
    manifest=load(HERE.parent/"archives.json")["archives"]
    controls=load(HERE/"control-sizes.json")
    assert len(groups)==11 and physical["results_sha256"]==sha256((HERE/"results.json").read_bytes()).hexdigest()
    assert result["frame_sha256"]==origin and len(result["rows"])==40
    assert len({(r["chunk"],r["position"]) for r in result["rows"]})==40
    assert set(r["case"] for r in result["rows"])==set(groups)-{"all"}
    for row in result["rows"]:
        mass=row["mass_ticks"]
        assert row["draw_counts"]=={str(q):max(1,round(F(q*mass,1<<47))) if mass else 0 for q in RATES}
    for q in RATES:
        data=result["fixed"][str(q)]
        buf=(HERE/data["file"]).read_bytes()
        assert sha256(buf).hexdigest()==data["wire_sha256"][0] and sha256(buf[:-32]).digest()==buf[-32:]
        assert len(buf)==data["wire_bytes"][0] and struct.unpack_from("<8sBII",buf)==(b"QCOUNT01",2,q,10)
        assert len(data["wire_bytes"])==len(set(data["wire_sha256"]))==128
        for name,scope in data["scopes"].items():
            ctrl=groups[name]["methods"]
            assert scope["native"]==ctrl["count"]["native"] and scope["linear"]==ctrl["count"]["expectation"]
            p=physical["restored_scopes"][str(q)][name]
            assert frac(p["A"])-frac(p["B"])==frac(p["contrast"])==frac(scope["first"])
            check_metrics(scope,frac(scope["native"]),scope["draws"])
            cat=ctrl["sample_count_budget"]
            original_k=manifest["sample_count_budget"]["k"]
            common=frac(cat["variance"])*original_k
            ks=[r["draw_counts"][str(q)] for r in result["rows"] if name=="all" or r["case"]==name]
            var=frac(scope["variance"])
            assert common/max(ks)<=var<=common/min(ks) and close(scope["sd"],math.sqrt(var))
        agg=data["scopes"]["all"]
        docs=[v for n,v in data["scopes"].items() if n!="all"]
        assert frac(agg["native"])==sum(frac(d["native"]) for d in docs)/10
        assert frac(agg["variance"])==sum(frac(d["variance"]) for d in docs)/100
        assert all(close(sum(d["draws"][i] for d in docs)/10,z) for i,z in enumerate(agg["draws"]))
    for cap,val in result["capped"].items():
        choices=[next((q for q in RATES if result["fixed"][str(q)]["wire_bytes"][i]<=int(cap)),0) for i in range(128)]
        near=manifest["nearest"]
        assert val["selection"]==choices
        assert val["wire_sha256"]==[result["fixed"][str(q)]["wire_sha256"][i] if q else near["sha256"] for i,q in enumerate(choices)]
        assert val["wire_bytes"]==[result["fixed"][str(q)]["wire_bytes"][i] if q else near["bytes"] for i,q in enumerate(choices)]
        assert len(controls["wire_bytes"])==128 and controls["wire_sha256"][0]==manifest["count"]["sha256"]
        ok=[n<=int(cap) for n in controls["wire_bytes"]]
        cc=controls["caps"][cap]
        assert cc["random_pass"]==sum(ok) and cc["nearest_fallback"]==128-sum(ok)
        assert cc["wire_sha256"]==[h if b else near["sha256"] for h,b in zip(controls["wire_sha256"],ok)]
        assert max(val["wire_bytes"])<=int(cap) and max(cc["wire_bytes"])<=int(cap)
        for case,r in val["scopes"].items():
            old=groups[case]["methods"];g=frac(old["count"]["native"])
            terminal=old["nearest"]["first_physical"]["value"]
            ds=[result["fixed"][str(q)]["scopes"][case]["draws"][i] if q else terminal for i,q in enumerate(choices)]
            check_metrics(r,g,ds)
            ctr=[z if b else terminal for z,b in zip(old["count"]["estimated_contrasts"],ok)]
            assert cc["scopes"][case]["strict_flips"]==sum(g*v<0 for v in ctr)
            assert close(sum(abs(x-float(g)) for x in ctr)/128,cc["scopes"][case]["MAE"])
        tested=[v for name,v in val["scopes"].items() if name!="all"]
        print(cap,{q:choices.count(q) for q in (*RATES,0)},val["scopes"]["all"]["mean_absolute_error"],
              val["scopes"]["all"]["strict_flips"],"document flips",sum(d["strict_flips"] for d in tested))
    print("3 first physical files, 384 candidate-independent byte receipts, 33 exact first contrasts, all 11 requests at both caps")


if __name__=="__main__":
    verify()
