"""Recompute conditional request prices from the recorded stage clocks, using only the standard library."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
METRICS = ("wall","user","system")


def load(root, family, request, suffix):
    obj=json.loads((root/(family+"-"+request+suffix+".json")).read_bytes())
    if not obj.get("complete") or len(obj["trials"]) != 2:
        raise ValueError("Incomplete cost trace")
    return obj


def add(stages, names):
    return {k:sum(stages[name][k] for name in names) for k in METRICS}


def prices(root):
    for family in ("smol135","qwen05"):
        for request in ("single","batch"):
            original=load(root,family,request,"")
            native=load(root,family,request,"-native")
            assert native["reference_sha256"] == hashlib.sha256((root/(family+"-"+request+".json")).read_bytes()).hexdigest()
            assert original["positions"]==24 and original["menus"]==native["menus"]
            for primary,extra in zip(original["trials"],native["trials"],strict=True):
                assert extra["pass"]==primary["pass"]
                assert primary["teacher_bitwise_equal"]
                clocks=primary["stages"]
                model=["model_open","teacher_forward","model_close"]
                for kind in ("dense","native","pure","mixed"):
                    if kind=="native":
                        stages={**clocks,**extra["stages"]}
                        receipt=extra
                    else:
                        stages=clocks
                        receipt=primary["packets"].get(kind,{})
                    if kind=="dense":
                        point=[*model,"dense_point"]
                        guarantee=[*model,"candidate_cert_partitions","dense_certificate"]
                        calls=1
                    else:
                        point=[kind+"_read",kind+"_point"]
                        calls=receipt["teacher_calls"]
                        assert calls==int(receipt["abstentions"]>0) and receipt["point_matches"]==original["menus"]
                        assert receipt.get("certificate_omitted") or (
                            receipt["eligible_matches"]==original["menus"] and receipt["bounds_exact"]==original["pairs"])
                        guarantee=[kind+"_read","candidate_cert_partitions",kind+"_certificate"]
                        if calls:
                            guarantee+=model+[kind+"_dense_fallback"]
                    measured=all(k in stages for k in guarantee)
                    yield dict(family=family,request=request,menus=original["menus"],trial=primary["pass"],method=kind,
                               point=add(stages,point),guarantee=add(stages,guarantee) if measured else None,
                               resident_guarantee=add(stages,[k for k in guarantee if k not in ("model_open","model_close")])
                               if measured else None,guarantee_teacher_calls=calls,abstentions=receipt.get("abstentions",0),
                               common_read=stages["candidate_read"])


def markdown(rows):
    print("| Family | Request | Reader | Point, s | Guaranteed, s | Guaranteed, resident teacher, s | Menus referred | Teacher calls for guarantee |")
    print("|---|---|---|---:|---:|---:|---:|---:|")
    for first,second in zip(rows[::2],rows[1::2],strict=True):
        def show(field):
            return " / ".join(f"{x[field]['wall']:.3f}" if x[field] is not None else "—" for x in (first,second))
        abstain=str(first["abstentions"]) if first["method"]!="dense" else "direct"
        print(f"| {first['family']} | {first['request']} ({first['menus']}) | {first['method']} | {show('point')} | "
              f"{show('guarantee')} | {show('resident_guarantee')} | {abstain} | {first['guarantee_teacher_calls']} |")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE)
    p.add_argument("--markdown",action="store_true")
    args=p.parse_args()
    rows=sorted(prices(args.root),key=lambda x:(("smol135","qwen05").index(x["family"]),("single","batch").index(x["request"]),
                ("dense","native","pure","mixed").index(x["method"]),x["trial"]))
    if args.markdown:
        markdown(rows)
    else:
        print(json.dumps(rows,indent=2,allow_nan=False))
