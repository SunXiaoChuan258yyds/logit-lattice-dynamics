"""Summarize physically regenerated Qwen enclosures and fixed witness assignments."""
import argparse
from fractions import Fraction as Q
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
AUDIT=HERE.parent
G=Q(1,10000)


def read(p):
    return json.loads(p.read_bytes())


def filehash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def topological(names,prec,sequence=()):
    remaining=set(names)-set(sequence)
    if not remaining:
        yield sequence
    for x in sorted(remaining):
        if not any(b==x and a in remaining for a,b in prec):
            yield from topological(names,prec,sequence+(x,))


def material(pair, mixed):
    lo,hi=pair
    if lo>=0 or hi<=0:
        return False
    return (-lo)*hi>G*(hi-lo) if mixed else min(-lo,hi)>G


def verify_historical_rows(base, arch):
    import numpy as np
    from physical_independent import project
    records=AUDIT/"native/orbits/evidence"/arch["row_record"]
    assert filehash(records)==arch["row_record_sha256"]
    with gzip.open(records,"rt",encoding="ascii") as f:
        hashes={(w,i,k+"/"+side):(h,c,digest) for k,w,side,i,h,c,digest,_,_ in map(json.loads,f)}
    folder=base/"qwen-stress/capture"
    teacher=np.load(folder/"teacher.npy",mmap_mode="r",allow_pickle=False)
    names=sorted(arch["inputs"]["candidate_npy"])
    arrays=[np.load(folder/(k+".npy"),mmap_mode="r",allow_pickle=False) for k in names]
    n,v=teacher.shape
    native=np.memmap(base/"qwen-stress/native/cell-0.u16",dtype="<u2",mode="r",offset=44,shape=(n,4+v))
    counts={}
    for w in (4,6):
        plans=read(HERE/f"qwen-prefix-{w}-filled-orders.json")
        selected={(i,plans["options"][j]) for r in plans["orders"] for i,j in enumerate(r["each_row_witness"])
                  if "/" in plans["options"][j]}
        for i,opt in selected:
            row,_=project(opt,{},i,teacher[i],names,[a[i].astype(float) for a in arrays],None,
                          native[i,4:]>>(16-w),None,None,None)
            valid_header,valid_codes,expect=hashes[w,i,opt]
            assert valid_header and valid_codes and hashlib.sha256(row.tobytes()).hexdigest()==expect
        counts[str(w)]=len(selected)
    return counts


def evaluate(tmp,base):
    arch=read(AUDIT/"native/orbits/evidence/qwen-stress.json")
    inputs=arch["inputs"]
    ext=read(tmp/"maximum.json")
    active_names=sorted(inputs["candidate_npy"])
    assert filehash(tmp/"maximum.json")==inputs["locked_maximum"]
    cert=read(tmp/"fullword.json")
    witness=read(tmp/"prefix12.json")
    assert cert["native_sha256"]==inputs["native_packet"]
    assert witness["physical_paid_prefix_sha256"]==inputs["prefixes"]["12"]
    prior=AUDIT/"native/fullword/normalizer/evidence"
    for f, obj, keys in [("prefix12-witness.json",witness,("rows","source_interval","witness_interval","physical_paid_prefix_sha256")),
                         ("ucrt-header-reader.json",cert,("rows","mean_signed_pair_bounds","native_read_bytes","native_sha256"))]:
        orig=read(prior/f)
        assert all(obj[k]==orig[k] for k in keys)
    u=Q(witness["source_interval"][0])
    v=-Q(witness["witness_interval"][1])
    assert u*v>G*(u+v)
    levels=[]
    for width in (4,6,8,12,16):
        stage=ext["maximum_pair_bounds_by_bits"][str(width)]
        assert stage["prefix_sha256"]==inputs["prefixes"][str(width)]
        outer={tuple(key.split("/")):list(map(Q,interval)) for key,interval in stage["physical_pair_intervals"].items()}
        assert len(outer)==10
        if width==6:
            for key in ("artemis-unsloth","unsloth-rom"):
                proof=read(HERE/f"six-bit-{key}.json")
                assert proof["inputs"]["prefix_sha256"]==stage["prefix_sha256"]
                a,b=proof["pair"]
                lo,hi=map(Q,proof["mean"])
                if (a,b) not in outer:
                    a,b,lo,hi=b,a,-hi,-lo
                outer[a,b]=[max(outer[a,b][0],lo),min(outer[a,b][1],hi)]
        if width==16:
            lo,hi=map(Q,next(iter(cert["mean_signed_pair_bounds"].values())))
            l,h=outer["rom","static"]
            outer["rom","static"]=[max(l,lo),min(h,hi)]
        assert all(l<=h for l,h in outer.values())
        precedences=[(a,b) if h<0 else (b,a) for (a,b),(l,h) in outer.items() if l>0 or h<0]
        extensions=list(topological(active_names,prec=precedences))
        encodings={}
        for label,mixed in (("deterministic",False),("randomized",True)):
            keys=sorted(pair for pair,interval in outer.items() if material(interval,mixed))
            encodings[label]={"messages":len({tuple(order.index(a)<order.index(b) for a,b in keys) for order in extensions}),
                              "unresolved_pairs":keys}
        level=dict(bits=width,read_bytes=stage["bytes"],prefix_sha256=stage["prefix_sha256"],
                   precedence=precedences,n_total_orders=len(extensions),
                   compatible_orders=extensions if width==6 else None,upper=encodings)
        if width<8:
            check=read(tmp/f"cross{width}.json")
            assert check["compiler"]["upstream_source_sha256"]==witness["cpp"]["upstream_source_sha256"]
            assert check["inputs"]==inputs and check["width"]==width
            all_witness_orders={tuple(row["order"]) for row in check["orders"]}
            assert len(all_witness_orders)==len(check["orders"])
            assert all(x in set(extensions) for x in all_witness_orders)
            assert all(Q(row["numpy_margin_lower"])>2*G for row in check["orders"])
            level.update(numpy_lower=len(all_witness_orders),cpp_unchanged_lower=check["cpp_intact_orders"],
                         cpp_fixed_fallback_lower=check["cpp_fallback_incompatible_orders"],
                         min_numpy_gap=check["numpy_minimum_margin"],counts=check["counts"],
                         min_cpp_fixed_fallback_gap=min(r["cpp_own_fallback_margin"] for r in check["orders"]))
            fix=read(tmp/f"amended{width}.json")
            assert fix["previous_receipt_sha256"]==filehash(tmp/f"cross{width}.json")
            assert fix["source_prefix_sha256"]==stage["prefix_sha256"]
            assert fix["cpp"]["upstream_source_sha256"]==check["compiler"]["upstream_source_sha256"]
            assert {tuple(r["order"]) for r in fix["orders"]}==all_witness_orders
            assert {(f["row"],f["option"]) for f in check["failures"]}=={(f["row"],f["option"]) for f in fix["selected_row_repairs"]}
            exact_count=sum(Q(x["margin_lower"])>2*G for x in fix["orders"])
            assert exact_count==fix["count_above_twice_gamma"]
            level.update(cpp_posthoc_lower=exact_count,min_posthoc_gap=fix["minimum_margin"],
                         repaired_by_grid=sum(not r["used_original"] for r in fix["selected_row_repairs"]),
                         retained_original_fallbacks=sum(r["used_original"] for r in fix["selected_row_repairs"]))
        else:
            level.update(numpy_lower=2 if width<16 else 1, cpp_unchanged_lower=2 if width<16 else 1)
        assert level["numpy_lower"]==encodings["deterministic"]["messages"]==encodings["randomized"]["messages"]
        levels.append(level)
    return dict(scope="Original retrospective Qwen five-file catalogue; independent per-position choices allowed.",
                inputs=inputs,levels=levels,randomized_8_12_witness_lower=float(u*v/(u+v)),
                historical_permutation_row_hashes=verify_historical_rows(base,arch),
                full_word_rom_static=next(iter(cert["mean_signed_pair_bounds"].values())),
                compiler=witness["cpp"])


def compact(summary, details):
    data=read(summary)
    assert data["detailed_receipt_sha256"]==filehash(details)
    rec=json.loads(gzip.decompress(details.read_bytes()))
    names=sorted(data["inputs"]["candidate_npy"])
    six=read(HERE/"physical-six-upper.json")
    assert six["prefix_sha256"]==data["inputs"]["prefixes"]["6"] and six["paid_bytes"]==17879852
    for pair,rows in six["row_upper"].items():
        assert len(rows)==six["rows"]==96
        assert sum(map(Q,rows),Q(0))/96<=Q(six["mean_upper"][pair])<0
    assert six["ucrt_dll_sha256"]==data["compiler"]["ucrtbase_sha256"]
    for level in data["levels"]:
        w=level["bits"]
        assert level["numpy_lower"]==level.get("cpp_posthoc_lower",level["cpp_unchanged_lower"])
        assert level["numpy_lower"]==level["upper"]["deterministic"]["messages"]==level["upper"]["randomized"]["messages"]
        assert level["prefix_sha256"]==data["inputs"]["prefixes"][str(w)]
        extensions=list(topological(names,level["precedence"]))
        assert len(extensions)==level["n_total_orders"]
        for enc in level["upper"].values():
            assert len({tuple(order.index(a)<order.index(b) for a,b in enc["unresolved_pairs"]) for order in extensions})==enc["messages"]
        if w not in (4,6):
            continue
        old,fix=rec[f"cross{w}"],rec[f"amended{w}"]
        plans=read(HERE/f"qwen-prefix-{w}-filled-orders.json")
        assert plans["prefix_sha256"]==level["prefix_sha256"]==old["inputs"]["prefixes"][str(w)]
        assert old["orders_sha256"]==filehash(HERE/f"qwen-prefix-{w}-filled-orders.json")
        changes={(r["row"],r["option"]):r["signed_cross_entropy_change_lower"] for r in fix["selected_row_repairs"]}
        assert set(changes)=={(r["row"],r["option"]) for r in old["failures"]}
        assert len(changes)==len(old["failures"])
        assert len(plans["orders"])==len(old["orders"])==len(fix["orders"])
        for p,o,f in zip(plans["orders"],old["orders"],fix["orders"]):
            assert p["order"]==o["order"]==f["order"] and Q(o["numpy_margin_lower"])>2*G
            ids=[names.index(k) for k in p["order"]]
            shifts=[Q(0)]*4
            for i,j in enumerate(p["each_row_witness"]):
                delta=changes.get((i,plans["options"][j]))
                if delta is not None:
                    for k,(a,b) in enumerate(zip(ids,ids[1:])):
                        shifts[k]+=Q(delta[a][b])
            lower=Q(o["numpy_margin_lower"])+min(shifts)/len(p["each_row_witness"])
            assert Q(f["margin_lower"])<=lower
        assert level["cpp_posthoc_lower"]==sum(Q(f["margin_lower"])>2*G for f in fix["orders"])
    print("Verified fixed row selections, hashes and all post-hoc margin corrections.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw_receipts",type=Path,nargs="?")
    ap.add_argument("--raw-root",type=Path)
    ap.add_argument("--summary",type=Path,default=HERE/"physical-independent-summary.json")
    ap.add_argument("--details",type=Path,default=HERE/"physical-independent-writers.json.gz")
    a=ap.parse_args()
    if a.raw_receipts is None:
        compact(a.summary,a.details)
        sys.exit(0)
    if a.raw_root is None:
        ap.error("Physical regeneration requires --raw-root.")
    result=evaluate(a.raw_receipts,a.raw_root)
    records={f"{stem}{w}":read(a.raw_receipts/f"{stem}{w}.json") for w in (4,6) for stem in ("cross","amended")}
    content=json.dumps(records,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    a.details.write_bytes(gzip.compress(content,mtime=0))
    result["detailed_receipt_sha256"]=filehash(a.details)
    a.summary.write_bytes((json.dumps(result,indent=1,allow_nan=False)+"\n").encode())
    compact(a.summary,a.details)
    for r in result["levels"]:
        print("width",r["bits"],"NumPy lower",r["numpy_lower"],"upper",r["upper"]["randomized"]["messages"],
              "C++ original assignments",r["cpp_unchanged_lower"],
              "C++ with verified adjustments",r.get("cpp_posthoc_lower",r["cpp_unchanged_lower"]))
