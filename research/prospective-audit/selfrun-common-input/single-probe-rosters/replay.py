"""Reconstruct pooled and published batch decisions from the sealed paired releases."""
import argparse
from fractions import Fraction
import hashlib
import json
from math import comb
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from identify import gain,identify

def read(path):
    return json.loads(path.read_bytes())


def count(decisions):
    tally = [0]*4
    for a,b in decisions:
        index = 2 if a and b else 0 if a else 1 if b else 3
        tally[index] += 1
    return tuple(tally)


def process(docs):
    rows = list(docs.values())
    pooled = tuple(map(sum,zip(*rows)))
    m = sum(rows[0])
    assert all(sum(r)==m for r in rows)
    n = len(rows)
    a,b,t,_ = pooled
    records = {}
    for k in sorted({1,2,m}):
        entry = identify(pooled,m,k)
        actual = sum(gain(r,k) for r in rows)
        assert entry["lower"]<=actual<=entry["upper"]
        naive = Fraction(a+t,n*m)**k-Fraction(b+t,n*m)**k
        entry.update(actual=actual, pooled_independent=str(naive))
        records[k]=entry
    return dict(documents=docs,counts=pooled,m=m,D=n,results=records)


def calculate():
    p=HERE.parent
    source=p/"publisher-forecast/decisions.json"
    sources=[source]
    data={}
    for family,obj in read(source)["models"].items():
        docs={}
        for doc, records in obj["documents"].items():
            a,b=(records[name]["eligible"] for name in ("mixed","pure"))
            assert set(a)==set(b) and len(a)==4
            docs[doc]=count((bool(a[k]),bool(b[k])) for k in a)
        data[family]=process(docs)
    # Known historical calibration, added as an explicitly retrospective contrast.
    older={}
    for family in ("lfm350","smol360"):
        source=p/"heldout-layout"/(family+"-forecast.json")
        sources.append(source)
        for panel,scope in read(source)["scopes"].items():
            pairs=[v["eligible"] for v in scope["decisions"].values()]
            older[family+"/"+panel]=count((bool(x["bitmapmix.avx2"]),bool(x["bitmap.avx2"])) for x in pairs)
    data["earlier-projection-panels"]=process(older)
    return {"sources":{f.relative_to(p).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
            "frames":data}


def report(data):
    print("## Sharp fallback savings at observed paired single-menu tallies\n")
    print("| Frame | D | m | One-probe tally (mixed only, pure only, both, neither) | Batch | Sharp call savings | Measured | Pooled iid |")
    print("|---|---:|---:|---|---:|---:|---:|---:|")
    for t,v in data["frames"].items():
        for k,x in v["results"].items():
            d=x["denominator"]; lo=str(Fraction(x["lower"],d)); hi=str(Fraction(x["upper"],d))
            print(f"| {t} | {v['D']} | {v['m']} | {','.join(map(str,v['counts']))} | {k} | [{lo}, {hi}] | {Fraction(x['actual'],d)} | {float(Fraction(x['pooled_independent'])):.6f} |")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",type=Path)
    args=parser.parse_args()
    out=calculate()
    if args.record:
        raw=(json.dumps(out,sort_keys=True,indent=2)+"\n").encode()
        if args.record.exists():
            assert raw==args.record.read_bytes()
        else:
            args.record.write_bytes(raw)
    report(out)
