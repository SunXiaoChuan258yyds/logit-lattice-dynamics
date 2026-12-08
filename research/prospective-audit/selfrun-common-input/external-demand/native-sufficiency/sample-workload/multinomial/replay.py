"""Recreate capped output/uncertainty summaries from the physical receipts with no model files."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import struct

HERE=Path(__file__).resolve().parent
RATES=(310400,155200,77600)


def read(path):
    return json.loads(path.read_bytes())


def frac(d):
    y=Fraction(int(d["numerator"]),int(d["denominator"]))
    assert float(y)==d["value"]
    return y


def close(x,y):
    return math.isclose(x,y,rel_tol=1e-12,abs_tol=5e-18)


def metrics(y,g,correct):
    assert len(y)==128
    delta=[x-float(g) for x in y]
    assert sum(x*g<0 for x in y)==correct["strict_flips"]
    assert sum(x==0 for x in y)==correct["ties"]
    assert sum((x>0)!=(g>0) for x in y)*int(abs(g)>Fraction(1,10000))==correct["regret_over_gamma"]
    assert close(sum(map(abs,delta))/128,correct["mean_absolute_error"])
    assert close(sum(delta)/128,correct["mean_signed_error"])
    assert [sorted(y)[i] for i in (3,124)]==correct["limits"]
    assert float(frac(correct["first"]))==y[0]


def make():
    path=HERE/"results.json"
    z=read(path); verification=read(HERE/"verification.json"); w=read(HERE.parent.parent/"random-workload/results.json")
    old=read(HERE.parent/"results.json"); fallback=read(HERE.parent/"count-fallback.json")
    assert sha256(path.read_bytes()).hexdigest()==verification["results_sha256"]
    assert len(z["rows"])==64 and len({(r["chunk"],r["position"]) for r in z["rows"]})==64
    blob=(HERE.parent/"first-243836.qsa").read_bytes()
    assert len(set(r["chunk"] for r in z["rows"]))==16
    for i,r in enumerate(z["rows"]):
        c,j,t,m,offset=struct.unpack_from("<IIIQI",blob,56+24*i)
        assert (c,j,t,m)==tuple(r[k] for k in ("chunk","position","target","mass_ticks"))
        for q in RATES:
            assert r["draw_counts"][str(q)]==(max(1,round(Fraction(q*m,1<<47))) if m else 0)
    fixed=z["fixed"]; cap_items={}
    for q in RATES:
        x=fixed[str(q)]
        lens=x["wire_bytes"]
        assert len(lens)==len(set(x["wire_sha256"]))==128
        data=(HERE/x["archive_first"]).read_bytes()
        assert len(data)==lens[0] and sha256(data).hexdigest()==x["wire_sha256"][0] and sha256(data[:-32]).digest()==data[-32:]
        assert struct.unpack_from("<8sBII",data)==(b"QCOUNT01",2,q,16)
        restored=verification["restored"][str(q)]
        assert x["first_physical_losses"]==restored["losses"]
        rowk=[r["draw_counts"][str(q)] for r in z["rows"]]
        for i,msg in enumerate(x["menus"]):
            assert msg["pair"]==w["pairs"][i]["pair"]
            g=frac(msg["native"]); m=frac(msg["linear"]); v=frac(msg["variance"])
            assert g==frac(w["pairs"][i]["machine"]) and m==frac(w["pairs"][i]["linear_expectation"])
            assert msg["sd"]==math.sqrt(v)
            ref,=[b for b in old["results"] if b["pair"]==msg["pair"] and b["cap"]==243836]
            total=frac(ref["variance"])*ref["k"]
            assert total/max(rowk)<=v<=total/min(rowk)
            assert msg["first"]==restored["contrasts"]["/".join(msg["pair"])]
            per=list(msg["chunk_draws"].values())
            assert len(per)==16 and all(len(r)==128 for r in per)
            assert all(close(sum(c[j] for c in per)/16,yy) for j,yy in enumerate(msg["draws"]))
            metrics(msg["draws"],g,msg)
        print(q,min(lens),median(lens),max(lens),[(m["strict_flips"],round(m["mean_absolute_error"],9)) for m in x["menus"]])
    for cap,entry in z["capped"].items():
        selected=[next((q for q in RATES if fixed[str(q)]["wire_bytes"][i]<=int(cap)),0) for i in range(128)]
        assert selected==entry["selection"]
        nearest=w["archives"][1]
        assert entry["wire_bytes"]==[fixed[str(q)]["wire_bytes"][i] if q else nearest["bytes"] for i,q in enumerate(selected)]
        assert entry["wire_sha256"]==[fixed[str(q)]["wire_sha256"][i] if q else nearest["sha256"] for i,q in enumerate(selected)]
        assert max(entry["wire_bytes"])<=int(cap) and fallback[cap]["all_within_cap"]
        cap_items[cap]={}
        for i,msg in enumerate(entry["menus"]):
            name="/".join(msg["pair"])
            ref=w["pairs"][i]
            near=ref["physical_nearest"]["contrast"]["value"]
            y=[fixed[str(q)]["menus"][i]["draws"][j] if q else near for j,q in enumerate(selected)]
            assert msg["draws"]==y
            metrics(y,frac(ref["machine"]),msg)
            by_chunk={}
            for c,native in verification["nearest_by_chunk"][name].items():
                by_chunk[c]=[fixed[str(q)]["menus"][i]["chunk_draws"][c][j] if q else native["value"] for j,q in enumerate(selected)]
            assert all(close(sum(a[j] for a in by_chunk.values())/16,v) for j,v in enumerate(y))
            cap_items[cap][name]=by_chunk
        print(cap,{q:selected.count(q) for q in (*RATES,0)},[(m["strict_flips"],round(m["mean_absolute_error"],9)) for m in entry["menus"]])
    return cap_items


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save-blocks",action="store_true")
    a=p.parse_args()
    out=make()
    target=HERE/"capped-blocks.json"
    if a.save_blocks:
        with target.open("x",encoding="ascii",newline="\n") as f:
            json.dump(out,f,separators=(",",":"));f.write("\n")
    else:
        assert out==read(target)
