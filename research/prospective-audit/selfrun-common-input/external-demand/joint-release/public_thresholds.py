"""Classify the published neutral E/W/K table at its reported precision, excluding a self-comparison."""
from collections import Counter
from decimal import Decimal
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"sources/grouped-decisions/fle-measurements.json"
KL=F(78,10000)
TOP_PP=F(1,2)


def rounded(s):
    d=Decimal(s)
    half=F(10)**d.as_tuple().exponent/2
    return F(d)-half,F(d)+half


def difference(a,b):
    lo,hi=rounded(a)
    reflo,refhi=rounded(b)
    return lo-refhi,hi-reflo


def main():
    study=json.loads(SOURCE.read_bytes())
    records=study["records"]
    base,=[r for r in records if r["candidate"]=="UD-IQ4_XS"]
    rows=[]
    for r in records:
        if r is base:
            continue
        for text in ("E","W","K"):
            lo,hi=difference(r["kl_nat"][text],base["kl_nat"][text])
            low,high=difference(base["top1_percent"][text],r["top1_percent"][text])
            state="pass" if hi<=KL and high<=TOP_PP else "fail" if lo>KL or low>TOP_PP else "open"
            rows.append(dict(publisher=r["publisher"],candidate=r["candidate"],text=text,
                             kl_interval=list(map(str,(lo,hi))),top_degradation_pp=list(map(str,(low,high))),state=state))
    counts=dict(Counter(r["state"] for r in rows))
    assert len(rows)==45
    out=dict(source_sha256=sha256(SOURCE.read_bytes()).hexdigest(),fixed_kl_allowance=str(KL),
             top_allowance_percentage_points=str(TOP_PP),rounding="closed half-unit at printed precision",
             counts=counts,rows=rows)
    path=HERE/"public-thresholds.json"
    blob=(json.dumps(out,indent=2)+"\n").encode()
    if path.exists():
        assert path.read_bytes()==blob
    else:
        path.write_bytes(blob)
    print(counts)
    print([r for r in rows if r["state"]=="open"])


if __name__=="__main__":
    main()
