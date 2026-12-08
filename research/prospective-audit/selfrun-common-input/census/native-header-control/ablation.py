"""Replay controlled removal of the mass field and compare eligibility throughout the tolerance range."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import replay


def comparison(pairs):
    # Each first number is the focal reader's exact binary64 threshold.
    left=sorted(x for x,y in pairs)
    right=sorted(y for x,y in pairs)
    endpoints=sorted({0.,*left,*right})
    diff=[(t,bisect_right(left,t)-bisect_right(right,t)) for t in endpoints]
    lo=min(diff,key=lambda x:x[1])
    hi=max(diff,key=lambda x:x[1])
    cells=Counter("smaller" if x<y else "larger" if x>y else "equal" for x,y in pairs)
    first_only=sum(x<=replay.GAMMA<y for x,y in pairs)
    second_only=sum(y<=replay.GAMMA<x for x,y in pairs)
    return {"menus":len(pairs),"smaller":cells["smaller"],"equal":cells["equal"],"larger":cells["larger"],
            "focal_certified":sum(x<=replay.GAMMA for x,y in pairs),"other_certified":sum(y<=replay.GAMMA for x,y in pairs),
            "focal_only_at_gamma":first_only,"other_only_at_gamma":second_only,
            "coverage_difference_min":lo[1],"first_minimum_at":lo[0],"coverage_difference_max":hi[1],"first_maximum_at":hi[0],
            "unique_thresholds_including_zero":len(diff),"negative_cells":sum(x<0 for _,x in diff),
            "zero_cells":sum(x==0 for _,x in diff),"positive_cells":sum(x>0 for _,x in diff)}


def run(only_bitmap=False,ledger=None):
    collect=defaultdict(lambda:defaultdict(list))
    audits={}
    for panel in ("census","panel1","panel2"):
        for fam in ("smol135","qwen05"):
            rows,_=replay.collect(panel,fam,thresholds=True)
            if not only_bitmap:
                off,audits[panel+"/"+fam]=replay.collect(panel,fam,ablation=True,thresholds=True)
            for i,r in enumerate(rows):
                scope="census" if panel=="census" else "natural-panels" if r["scope"]=="all" else "natural-documents"
                groups=(scope,scope+"/"+fam)
                if not only_bitmap:
                    assert all(r[k]==off[i][k] for k in ("panel","family","scope","menu","old","reference"))
                    for m in replay.MODES:
                        a,b=r["thresholds"][m],off[i]["thresholds"][m]
                        for g in groups:
                            collect[g]["two_minus_ablated/"+m].append((a,b))
                if ledger is not None:
                    item={k:r[k] for k in ("panel","family","scope","menu")}
                    item.update(two_header=r["thresholds"],eligible_two_header=r["new"],pure_bitmap=r["pure_thresholds"])
                    if not only_bitmap:
                        item.update(without_header=off[i]["thresholds"],eligible_without_header=off[i]["new"])
                    ledger.append(item)
                for m in ("offset","avx2"):
                    a,b=r["thresholds"]["bitmap_"+m],r["pure_thresholds"][m]
                    for g in groups:
                        collect[g]["bitmap_mixed_minus_pure/"+m].append((a,b))
    return {"protocol":"9d697685a6dc48bc3ce5cf019c142a81735a1abf","no_mass_audits":audits,
            "groups":{g:{k:comparison(v) for k,v in kinds.items()} for g,kinds in collect.items()}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only-bitmap",action="store_true")
    p.add_argument("--out",type=Path)
    p.add_argument("--ledger",type=Path,help="Write compressed per-menu thresholds and eligible-action sets")
    args=p.parse_args()
    ledger=[] if args.ledger else None
    result=run(args.only_bitmap,ledger)
    for name,kinds in result["groups"].items():
        print(name)
        for kind,x in kinds.items():
            print(kind,"small/equal/large",x["smaller"],x["equal"],x["larger"],"gamma +/-",
                  x["focal_only_at_gamma"],x["other_only_at_gamma"],"coverage min/max",
                  x["coverage_difference_min"],x["coverage_difference_max"])
    if args.out:
        raw=(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
        if args.out.exists():
            if args.out.read_bytes()!=raw:
                raise FileExistsError(args.out)
        else:
            args.out.write_bytes(raw)
    if args.ledger:
        payload=("\n".join(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False) for x in ledger)+"\n").encode()
        if args.ledger.exists():
            if gzip.decompress(args.ledger.read_bytes())!=payload:
                raise FileExistsError(args.ledger)
        else:
            args.ledger.write_bytes(gzip.compress(payload,mtime=0))
