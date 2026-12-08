"""Post-read audit of the header mass prediction and differential check of the native implementation."""
import argparse
from collections import Counter
from decimal import Decimal, localcontext
import gzip
import json
from pathlib import Path

from reader import HERE, SEAL, inputs, np, r
from normalizer import bounds_from_codes, certified_mass
from compare import menu_inventory


def check(work,panel,family):
    key=panel+"-"+family
    output=json.loads(gzip.decompress((HERE/"records"/(key+".json.gz")).read_bytes()))
    root,original,packets,_,_,v,docs,rhash,arr=inputs(work,panel,family)
    assert r.digest(root/"teacher.npy")==packets["teacher_sha256"]
    teacher=np.load(root/"teacher.npy",mmap_mode="r",allow_pickle=False)
    assert teacher.shape==(24,v) and teacher.dtype.str=="<f4"
    menus=menu_inventory(panel,original)
    a,b=sorted(next(iter(menus.values())))[:2]
    checked=0
    patterns=Counter()
    endpoints=0
    min_slack=float("inf")
    for doc,ixs in docs.items():
        rows=output["documents"][doc]["rows"]
        _,heads,codes=list(r.native_rows(root/"packets",doc,len(ixs),v,rhash,packets["docs"][doc]["native"]))[-1]
        for j,i in enumerate(ixs):
            trace=rows[j]["trace"]["native"]
            if trace["reason"]:
                continue
            z=teacher[i]
            lo,hi,_=certified_mass(z)
            left,right=trace["header_mass"]
            assert left<=float(lo)<=float(hi)<=right,(key,doc,i)
            min_slack=min(min_slack,float(lo)-left,right-float(hi))
            peak=z.max()
            floor=max(z.min(),np.float32(peak-np.float32(16)))
            with localcontext() as ctx:
                ctx.prec=60
                scale=(Decimal.from_float(float(peak))-Decimal.from_float(float(floor))-16).exp()
                assert Decimal.from_float(trace["peak_band"][0])<=scale<=Decimal.from_float(trace["peak_band"][1])
            checked+=1
            size=trace["surviving_peaks"]
            patterns[size]+=1
            if patterns[size]==1:
                alternate,anchors=bounds_from_codes(float(heads[j][0]),codes[j],8,arr[a][i],arr[b][i],{"ref":(left,right)})
                assert anchors==size and alternate["ref"]==rows[j]["bounds"]["native"][a+"/"+b]
                endpoints+=2
    return {"admitted_dense_mass_and_peak_checks":checked,"minimum_absolute_mass_margin":min_slack,
            "native_rows_by_peak_count":dict(patterns),"legacy_native_endpoints_bitwise_identical":endpoints}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    all_checks={p+"/"+f:check(a.work,p,f) for p in ("census","panel1","panel2") for f in ("smol135","qwen05")}
    r.save(a.output,{"protocol":SEAL,"checks":all_checks})
    print(json.dumps(all_checks,indent=2))
