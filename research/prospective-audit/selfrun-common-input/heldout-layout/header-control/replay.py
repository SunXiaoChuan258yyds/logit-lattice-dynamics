"""Rebuild the post-reveal four-cell table and all eligibility set differences from stored endpoints."""
import argparse
from collections import Counter
from decimal import Decimal
from fractions import Fraction as F
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from portable import STUDY,FAMILIES,GAMMA,PANELS,digest,directed,eligibility,original_menu_rows,read

METHODS=("native8","bitmapmix.offset","bitmapmix.avx2")
LOCK="e514dbbf535bcc5e90965e52425468f74c861b5c"


def means(intervals):
    def side(i,sgn):
        return math.nextafter(math.nextafter(math.fsum(x[i] for x in intervals),sgn)/len(intervals),sgn)
    return [side(0,-math.inf),side(1,math.inf)]


def compare(a,b):
    aa,bb=set(a),set(b)
    return dict(common=len(aa&bb),first_only=sorted(aa-bb),second_only=sorted(bb-aa))


def report(rows):
    allids={r["id"] for r in rows}
    def select(method):
        return sorted(r["id"] for r in rows if r["eligible"][method])
    stat={}
    for key in METHODS:
        prior,off,on=map(select,(key,key+".off",key+".on"))
        assert set(prior)<=set(on) and set(prior)<=set(off)
        modes=("offset","avx2") if key=="native8" else [key.split(".")[-1]]
        checks={}
        for mode in modes:
            pure=select("bitmap."+mode)
            checks[mode]={state:compare(new,pure) for state,new in (("off",off),("on",on))}
            for state in ("off","on"):
                diff=checks[mode][state]
                union=diff["common"]+len(diff["first_only"])+len(diff["second_only"])
                diff["neither"]=len(allids)-union
        stat[key]=dict(original=len(prior),no_mass=len(off),two_header=len(on),
                       old_to_two=compare(on,prior),old_to_no_mass=compare(off,prior),
                       no_mass_to_two=compare(on,off),vs_pure=checks)
    return dict(menus=len(rows),pure={m:len(select("bitmap."+m)) for m in ("offset","avx2")},methods=stat)


def header_menu_rows(root=None):
    directory=HERE if root is None else Path(root)
    study=directory.parent
    original=original_menu_rows(study)
    output=[]
    checks={}
    for f in FAMILIES:
        obj=json.loads(gzip.decompress((directory/(f+".json.gz")).read_bytes()))
        assert obj["family"]==f and obj["lock"]==LOCK and obj["post_reveal"]=="7de52505dbc8a02a4750e110d63bbf78da33e964"
        assert obj["reader_sha256"]=="d3306b1d721119bfc398be3191ac404a84d7abd0dfb1dcdba903515a32ef0d8b"
        for k,sha in obj["source_sha256"].items():assert sha==digest(study/(f+"-"+k+".json"))
        packet=read(study/(f+"-packets.json"));pred=read(study/(f+"-forecast.json"));rev=read(study/(f+"-reveal.json"))
        assert obj["candidates"]==pred["candidates"] and obj["teacher_sha256"]==packet["teacher_array_sha256"]
        assert obj["rows_sha256"]==packet["rows_sha256"]==pred["rows_sha256"] and len(obj["rows"])==24
        assert all(packet["writer"][k]==v for k,v in obj["writer"].items())
        dense=obj["dense_source_rows"]
        dense_bytes=(json.dumps(dense,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
        assert hashlib.sha256(dense_bytes).hexdigest()==rev["dense_rows_sha256"] and len(dense)==24
        min_row,min_scope={},{}
        counts=Counter()
        fallbacks=Counter()
        mass_slack=[]
        for i,(row,d) in enumerate(zip(obj["rows"],dense,strict=True)):
            assert row["index"]==i==d["row"] and row["doc"]==d["doc"]
            fr=packet["files"][row["doc"]]
            assert row["receipts"]==dict(native=fr["native"]["8"],mixed=fr["mixed"])
            for k,trace in row["trace"].items():
                counts["diagnostic_rows"]+=1
                if trace["reason"]:
                    fallbacks[trace["reason"]]+=1
                elif k.endswith(".on"):
                    a,b=trace["header_mass"];l,u=row["mass"]
                    assert a<=l<=u<=b and Decimal.from_float(trace["peak_band"][0])<=Decimal(row["peak"])<=Decimal.from_float(trace["peak_band"][1])
                    mass_slack.append(min(l-a,b-u));counts["mass_and_peak"]+=1
            assert set(row["bounds"])=={k+"."+s for k in METHODS for s in ("off","on")}
            for method,pairs in row["bounds"].items():
                assert len(pairs)==36 and set(pairs)==set(d["bounds"])
                for pair,(l,u) in pairs.items():
                    a,b=d["bounds"][pair]
                    assert l<=a<=b<=u
                    min_row[method]=min(min_row.get(method,math.inf),a-l,u-b)
                    counts["row_checks"]+=1
        for panel in PANELS:
            p=pred["scopes"][panel]
            ix=p["rows"]
            assert list(ix)==(list(range(12)) if panel=="python" else list(range(12,24)))
            bounds={}
            for method in METHODS:
                for state in ("off","on"):
                    tag=method+"."+state
                    batch={}
                    for key,old in p["bounds"][method].items():
                        first,second=means([obj["rows"][i]["bounds"][tag][key] for i in ix])
                        l,u=max(first,old[0]),min(second,old[1])
                        assert l<=u
                        true=[sum(F(dense[i]["bounds"][key][side]) for i in ix)/len(ix) for side in (0,1)]
                        assert F(l)<=true[0]<=true[1]<=F(u)
                        min_scope[tag]=min(min_scope.get(tag,math.inf),float(true[0]-F(l)),float(F(u)-true[1]))
                        counts["scope_checks"]+=1
                        batch[key]=[l,u]
                    bounds[tag]=batch
            for old in original:
                if (old["family"],old["panel"])!=(f,panel):continue
                files=old["names"]
                eligible={k:list(x) for k,x in old["eligible"].items()}
                eligible.update({k:eligibility(batch,files) for k,batch in bounds.items()})
                assert all(F(directed(rev["scopes"][panel]["dense_pairs"],a,old["winner"])[1])<=GAMMA
                           for key in bounds for a in eligible[key])
                output.append(dict(id=f+"/"+panel+"/"+old["menu"],family=f,panel=panel,menu=old["menu"],
                                   winner=old["winner"],eligible=eligible))
        checks[f]=dict(counts=dict(counts),fallbacks=dict(fallbacks),min_row_slack=min_row,min_panel_slack=min_scope,
                       min_mass_slack=min(mass_slack) if mass_slack else None,rows=len(dense),re_emitted_native_documents=12)
    assert len(output)==336
    return output,checks


def result(root=None):
    rows,checks=header_menu_rows(root)
    cells={f+"/"+p:report([r for r in rows if (r["family"],r["panel"])==(f,p)]) for f in FAMILIES for p in PANELS}
    return dict(post_reveal_lock=LOCK,cells=cells,all=report(rows),checks=checks)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--save",action="store_true")
    opt=p.parse_args()
    obj=result()
    target=HERE/"summary.json"
    if opt.save:
        raw=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
        if target.exists():assert target.read_bytes()==raw
        else:target.write_bytes(raw)
    elif target.exists():
        assert read(target)==obj
    print("cell | pure offset/AVX2 | original,no W(h),both headers: native8; mixed offset; mixed AVX2")
    for k,x in {**obj["cells"],"all":obj["all"]}.items():
        print(k,[x["pure"][m] for m in ("offset","avx2")],
              [[x["methods"][m][s] for s in ("original","no_mass","two_header")] for m in METHODS])
