"""Supplemental eight-bit native receiver for the identical timing requests."""
from collections import defaultdict
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path

from measure import STUDY, r, np, pairs_for, candidates_for, dense_cert, eligible, read, timed


def load_rows(root, docs, v, rhash, receipts):
    output = []
    for d in docs:
        it = r.native_rows(root/"packets",d,2,v,rhash,receipts[d]["native"])
        levels = list(it)
        bits,heads,codes = levels[-1]
        assert bits==8 and len(levels)==2
        output.extend((float(h[0]),c) for h,c in zip(heads,codes,strict=True))
    return output


def point(rows, arr, menus):
    scores = defaultdict(list)
    for i,(scale,codes) in enumerate(rows):
        if 2**-30 <= scale <= 32/65535:
            lo,hi = r.weight_table(scale,8)
            w = lo[codes]+hi[codes]
            w /= w.sum()
        else:
            w = np.full(len(codes),1/len(codes))
        for a,x in arr.items():
            scores[a].append(-float(np.sum(w*r.normalized(x[i]))))
    means = {a:r.mean(s) for a,s in scores.items()}
    return {k:min(m,key=lambda a:(means[a],a)) for k,m in menus.items()}


def certificate(rows,arr,parts,menus):
    values = defaultdict(list)
    pairs = pairs_for(menus)
    for i,(scale,codes) in enumerate(rows):
        box = r.PeakBox(scale,codes,8)
        raw = {a:m[i].astype(float) for a,m in arr.items()}
        for a,b in pairs:
            contrast = r.contrast_with_partitions(raw[a],raw[b],parts[a][i],parts[b][i])
            values[a+"/"+b].append(r.pair_from_parts(box,*contrast))
    bounds = {k:r.intervals(x) for k,x in values.items()}
    return {k:eligible(m,bounds) for k,m in menus.items()},bounds


def run(args):
    root = args.work/args.family
    forecast = read(STUDY/"census/records"/(args.family+"-forecast.json"))
    original = read(args.reference)
    assert original["complete"] and original["family"]==args.family and original["request"]==args.request
    h = original["inputs"]["rows"]
    assert h==r.digest(root/"rows.json")==forecast["rows_sha256"]
    assert r.digest(root/"teacher.npy")==original["inputs"]["teacher_npy"]
    z = np.load(root/"teacher.npy")
    menus = {k:v["names"] for k,v in forecast["menus"].items() if
             args.request=="batch" or original["single_key"]==k}
    names = candidates_for(menus)
    paths = {a:args.work/"census"/args.family/(a+".npy") for a in names}
    assert all(r.digest(p)==original["inputs"]["candidate_sha256"][a] for a,p in paths.items())
    manifest = read(STUDY/"records"/args.family/"packets.json")["docs"]
    docs = [d["id"] for d in read(root/"rows.json")["documents"]]
    stages = []
    result = dict(family=args.family,request=args.request,reference_sha256=r.digest(args.reference),menus=len(menus),
                  started=datetime.now(timezone.utc).isoformat(),native_bytes=sum(manifest[d]["native"]["8"]["bytes"] for d in docs),trials=stages)
    if args.out.exists():
        raise FileExistsError(args.out)
    def save():
        tmp=args.out.with_suffix(".partial")
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        tmp.replace(args.out)
    slow=False
    for trial in (1,2):
        t={}
        info={"pass":trial,"stages":t}
        stages.append(info)
        arr=timed(t,"candidate_read",lambda:{a:np.load(p,allow_pickle=False) for a,p in paths.items()})
        rows=timed(t,"native_read",load_rows,root,docs,z.shape[1],h,manifest)
        picks=timed(t,"native_point",point,rows,arr,menus)
        assert all(picks[k]==forecast["menus"][k]["picks"]["8"]["midpoint"] for k in menus)
        parts=timed(t,"candidate_cert_partitions",lambda:{a:[r.certified_softmax(x)[2] for x in mat] for a,mat in arr.items()})
        if slow:
            info["certificate_omitted"]="first service certificate exceeded 120 wall seconds"
        else:
            actions,bounds=timed(t,"native_certificate",certificate,rows,arr,parts,menus)
            reference=forecast["tiers"]["8"]["paired"]
            assert all(tuple(val)==tuple(reference[k]) for k,val in bounds.items())
            for k,good in actions.items():
                release=forecast["menus"][k]["picks"]["8"]["paired"]
                assert (release is None and not good) or release in good
            info.update(eligible_matches=len(actions),bounds_exact=len(bounds))
            abstain={k:m for k,m in menus.items() if not actions[k]}
            slow=args.request=="batch" and t["native_certificate"]["wall"]>120
        info.update(point_matches=len(picks),abstentions=len(abstain),fallback_candidates=len(candidates_for(abstain)),
                    teacher_calls=int(bool(abstain)))
        if abstain:
            residual,_=timed(t,"native_dense_fallback",dense_cert,z,arr,parts,abstain)
            assert all(residual.values())
        save()
        print(args.family,args.request,trial,"ok",flush=True)
    result["complete"]=True
    save()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--family",choices=("smol135","qwen05"),required=True)
    p.add_argument("--request",choices=("single","batch"),required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
