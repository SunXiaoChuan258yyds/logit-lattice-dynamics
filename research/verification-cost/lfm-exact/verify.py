"""Reconstruct witnesses, check exact cache bytes, and audit both budget-34 bounds."""
import argparse
import hashlib
from collections import defaultdict
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

from lfm_exact import (DENOMINATOR, HERE, RIVAL, ROOT, SOURCE, WIN, as_ticks, evaluate,
                       certificate_packet, certified_softmax, concentrate, digest_file,
                       input_arrays, metadata, opened_bounds, point_packet, rows, sha, write_json)
from market_cross_family import load


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def decimal_head(z, ids):
    """Independent positive Decimal summation for each quantized probability floor."""
    with localcontext() as ctx:
        ctx.prec=64
        vals,counts=np.unique(z,return_counts=True)
        peak=Decimal.from_float(float(vals[-1]))
        exps={float(v):(Decimal.from_float(float(v))-peak).exp() for v in vals}
        total=sum(exps[float(v)]*int(c) for v,c in zip(vals,counts))
        eps=Decimal("1e-48")
        floors=[]
        for j in ids:
            p=(1<<40)*exps[float(z[j])]/total
            a,b=int(p*(1-eps)),int(p*(1+eps))
            if a!=b:
                raise ArithmeticError("Decimal cross-check encountered an undecidable floor")
            floors.append(a)
    return floors


def check_raw(archive):
    manifest,panel,_=metadata()
    inputs=input_arrays(archive,manifest)
    witnesses=defaultdict(list)
    for r in rows(HERE/"concentrated.csv"):
        witnesses[r["article"],int(r["position"])].append(r)
    old={(r["article"],int(r["position"])):r for r in rows(SOURCE/"permutation.csv")}
    physically_same=matching_both=0
    point_hash=[hashlib.sha256(),hashlib.sha256()]
    strict_hash=hashlib.sha256()
    for i,item in enumerate(panel):
        key=item["doc"],item["position"]
        z=inputs["teacher"][i]
        a,b=(inputs[n][i].astype(float) for n in (WIN,RIVAL))
        za,zb=(certified_softmax(q)[2] for q in (a,b))
        original_soft=certified_softmax(z)
        physical=certificate_packet(z,512,original_soft)
        if sha(physical.tobytes())!=old[key]["certificate_packet_sha256"]:
            raise ArithmeticError("Original strict packet disagrees with the frozen row")
        real=as_ticks(*opened_bounds(original_soft,a,b,za,zb))
        require(real==tuple(int(old[key][q]) for q in ("real_lo","real_hi")), "Original KL gap changed")
        strict_hash.update(physical.tobytes())
        _,_,original_ids,original_bf16=point_packet(z)
        for h,data in zip(point_hash,(original_ids,original_bf16)):
            h.update(data)
        free=np.flatnonzero(z<z[int(physical["id"][-1])])
        # On this archive every subtraction is exact in binary64 (verified by TwoSum).
        delta=b-a
        y=delta-b
        residue=(b-(delta-y))+(-a-y)
        if np.any(residue):
            raise ArithmeticError("Use expansion sorting for nonzero residues")
        priority=free[np.argsort(-delta[free],kind="stable")]
        row_has_both=False
        for r in witnesses[key]:
            alt=concentrate(z,free,priority,float(r["cap_gap"]))
            if sha(alt.tobytes())!=r["alternative_f32_sha256"] or not np.isfinite(alt).all():
                raise ArithmeticError("FP32 witness reconstruction failed")
            soft=certified_softmax(alt)
            packet=certificate_packet(alt,512,soft)
            require(packet.tobytes()==physical.tobytes(), "Alternative changes the probability packet")
            require(list(packet["ticks"])==decimal_head(alt,packet["id"]), "Decimal head floor disagrees")
            _,_,ids,bf=point_packet(alt)
            require((sha(ids),sha(bf))==(r["point_ids_sha256"],r["point_bf16_sha256"]), "Point packet digest changed")
            same=(ids==original_ids and bf==original_bf16)
            require(same==bool(int(r["same_point"])), "Point packet equality flag disagrees")
            require(as_ticks(*opened_bounds(soft,a,b,za,zb))==tuple(int(r[q]) for q in ("alt_lo","alt_hi")),
                    "Alternative KL gap changed")
            physically_same+=1
            row_has_both|=same
        matching_both+=int(row_has_both)
        if (i+1)%32==0:
            print(f"Direct raw cross-check: {i+1}/192 rows",flush=True)
    lock=load(SOURCE/"order.json")
    require([h.hexdigest() for h in point_hash]==[lock["point_ids_sha256"],lock["point_bf16_sha256"]],
            "Original point packet field hashes changed")
    require(strict_hash.hexdigest()==lock["certificate_packet_sha256"], "Original probability packet hash changed")
    require(matching_both==192 and physically_same==195, "Incomplete raw witness coverage")
    return dict(original_rows=192,strict_byte_identical_alternatives=physically_same,
                rows_with_pairwise_byte_identical_both=matching_both,
                independently_checked_Decimal_floors=512*physically_same)


def check_cover():
    result=load(HERE/"exact.json")
    if evaluate()!=result:
        raise ArithmeticError("Compact LFM2 evidence differs from the archived certificate")
    old=rows(SOURCE/"article-bounds.csv")
    selected=set(result["covering_open_articles"])
    actual=defaultdict(int)
    tally=defaultdict(int)
    for r in old:
        tally[r["rival"]]+=int(r["opened_hi"] if r["article"] in selected else r["unopened_hi"])
        actual[r["rival"]]+=int(r["opened_hi"])
    require(len(selected)==35 and len(tally)==15 and tally==result["all_rival_upper_at_sufficient"],
            "Sufficient subset or full-library upper bounds changed")
    require(10000*max(tally.values())<=DENOMINATOR, "Selected articles do not certify the choice")
    require(10000*max(actual.values()) < -DENOMINATOR, "Another actual action might meet the tolerance")
    ix=defaultdict(list)
    for r in rows(HERE/"concentrated.csv"):
        ix[r["article"],r["position"]].append(r)
    ans={}
    for both,mode in ((False,"strict_packet"),(True,"both_packets")):
        base,extra=defaultdict(int),defaultdict(int)
        for key,v in ix.items():
            use=[r for r in v if not both or r["same_point"]=="1"]
            require(use and len({r["real_lo"] for r in use})==1, "Missing compatible alternative or conflicting original gap")
            r=max(use,key=lambda r:int(r["alt_lo"]))
            base[key[0]]+=int(r["real_lo"])
            extra[key[0]]+=max(0,int(r["alt_lo"])-int(r["real_lo"]))
        # With 34 opened articles, the other 14 can collectively contribute at
        # least their 14 smallest individual extra terms, regardless of selection.
        value=sum(base.values())+sum(sorted(extra.values())[:14])
        require(len(base)==48 and len(ix)==192 and value==result["witness"][mode]["lower_at_34"],
                "The complementary 14-article sum disagrees")
        require(10000*value>DENOMINATOR, "34 articles cannot be excluded by these witnesses")
        ans[mode]=value
    return dict(budget=34,lower_numerators=ans,denominator=DENOMINATOR,upper_at_35=max(tally.values()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,help="Check all raw teacher and candidate rows")
    parser.add_argument("--out",type=Path,help="Write a new verification receipt here")
    args=parser.parse_args()
    output=dict(compact=check_cover())
    if args.archive:
        output["physical"]=check_raw(args.archive)
        output["digests"]={f:digest_file(HERE/f) for f in ("lfm_exact.py","exact.json","concentrated.csv","verify.py")}
        output["dependency_digests"]={f:digest_file(ROOT/"experiments"/f) for f in
                                      ("market_score.py","market_cross_family.py","market_sensitivity.py",
                                       "rank_consumer.py","verified_storage.py","rank_native_gguf.py")}
        write_json(args.out or HERE/"verified.json",output)
    else:
        archived=load(HERE/"verified.json")
        if output["compact"]!=archived["compact"]:
            raise ArithmeticError("Independent integer calculation differs from the raw verification receipt")
        if args.out:
            write_json(args.out,output)
    print("LFM2 requires exactly 35 of 48 articles under either cache contract.")
