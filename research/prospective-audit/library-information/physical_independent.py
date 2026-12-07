"""Physically re-encode the declared Qwen order assignments under both pinned writers."""
import argparse
from collections import Counter
import ctypes
from fractions import Fraction as F
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent / "native"
sys.path[:0] = [str(NATIVE / "orbits"), str(NATIVE / "fullword"), str(HERE)]
from check_cpp_writer import compiled_writer
from redistribute import code_edges, waterfill
import physical
from native_intervals import encode_source_row
from market_score import certified_softmax
from verified_storage import pair_sum


def load(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def project(selected, family, i, z, names, logits, ds, high, lower, upper, target):
    peak = z.max()
    if selected == "original":
        return z, None
    if selected.startswith("fill-") or selected.startswith("extra-"):
        kind, idx = selected.split("-")
        record = family[kind]["directions"][int(idx)]
        value, expected_sha, _ = record["rows"][i]
        proj = sum(a*b for a,b in zip(record["coefficients"],ds))
        if kind == "fill":
            if value is None:
                return z, expected_sha
            top = np.flatnonzero(high == high.max())
            j = top[np.argmax(proj[top])]
            lo = lower.copy()
            lo[j] = peak
            candidate = waterfill(lo,upper,np.argsort(-proj,kind="stable"),peak,target,value)
            if candidate is None:
                raise AssertionError((i,selected,"missing sealed fill"))
            return candidate, expected_sha
        if value == 0:
            return z, expected_sha
        idx = np.lexsort((proj,high))
    else:
        a,b,side = selected.split("/")
        x,y = (logits[names.index(j)] for j in (a,b))
        diff = y-x
        part = diff-y
        residual = (y-(diff-part))+(-x-part)
        sign = 1 if side == "max" else -1
        idx = np.lexsort((sign*diff,high) if not np.any(residual) else (sign*residual,sign*diff,high))
        expected_sha = None
    candidate = np.empty_like(z)
    candidate[idx] = np.sort(z,kind="stable")
    return candidate, expected_sha


def disagreements(words, target, shift):
    return (bool(np.any(words[:2]!=target[:2])),bool(np.any(words[2:4]!=target[2:4])),
            int(np.count_nonzero((words[4:]>>shift)!=(target[4:]>>shift))))


def score(row, logits, partitions):
    # Independent cross-entropies (the published construction used losses relative to file zero).
    p, eps, _ = certified_softmax(row)
    result = []
    for z,(lo,hi) in zip(logits,partitions):
        mean = pair_sum(p*z)
        guard = 2*eps*float(abs(z).max()) + 2**-35
        result.append((F(math.nextafter(lo-mean-guard,-math.inf)),F(math.nextafter(hi-mean+guard,math.inf))))
    return result


def margin(selected, order):
    return min(sum((r[b][0]-r[a][1] for r in selected),F(0))/len(selected) for a,b in zip(order,order[1:]))


def run(width, base, cpp):
    archive = load(NATIVE / "orbits/evidence/qwen-stress.json")["inputs"]
    names = sorted(archive["candidate_npy"])
    inputs = {}
    for name, expected in {"teacher":archive["teacher_npy"],**archive["candidate_npy"]}.items():
        path = base/"qwen-stress/capture"/(name+".npy")
        assert physical.sha(path) == expected
        inputs[name] = np.load(path,mmap_mode="r",allow_pickle=False)
    teacher = inputs.pop("teacher")
    n,v = teacher.shape
    assert n==96 and all(a.shape==teacher.shape and a.dtype.str=="<f4" for a in [teacher,*inputs.values()])
    raw = physical.paid_rows(base,width,archive,(n,v))
    order_path = HERE/f"qwen-prefix-{width}-filled-orders.json"
    plans = load(order_path)
    assert plans["prefix_sha256"]==archive["prefixes"][str(width)] and plans["rows"]==n
    families={"fill":load(HERE/f"qwen-prefix-{width}-filled.json.gz")}
    if width==4:
        families["extra"]=load(HERE/"qwen-prefix-4-extra.json.gz")
    results=[]
    failures=[]
    counter=Counter()
    original_scores=[]
    sessions=[{} for _ in range(n)]
    choices=plans["options"]
    shift=16-width
    original_hash=hashlib.sha256()
    for i,z in enumerate(teacher):
        expected=raw[i].view("<u2")
        cpp_source=cpp(z)
        original_hash.update(cpp_source.tobytes())
        assert encode_source_row(z)==raw[i].tobytes()
        counter["original_cpp_vs_numpy_fullword_mismatches"]+=int(np.any(cpp_source!=expected))
        common=not any(disagreements(cpp_source,expected,shift))
        counter["original_cpp_vs_numpy_prefix_mismatches"]+=int(not common)
        scale=expected[:2].view("<f4")[0]; peak=z.max()
        high=expected[4:]>>shift
        lower,upper=code_edges(scale,np.float32(peak-16),peak,np.float32(peak-100))
        lower,upper=lower[high<<shift],upper[(high<<shift)|((1<<shift)-1)]
        target=np.exp(z.astype(float)-float(peak)).sum()
        logits=[inputs[k][i].astype(np.float64) for k in names]
        assert all(abs(a).max()<512 for a in logits)
        ds=[logits[0]-a for a in logits]
        partitions=[certified_softmax(a)[2] for a in logits]
        original_scores.append(score(z,logits,partitions))
        needed=sorted({r["each_row_witness"][i] for r in plans["orders"]})
        for idx in needed:
            opt=choices[idx]
            alt, proposed_sha=project(opt,families,i,z,names,logits,ds,high,lower,upper,target)
            if proposed_sha:
                assert hashlib.sha256(alt.tobytes()).hexdigest()==proposed_sha
            py=np.frombuffer(encode_source_row(alt),dtype="<u2")
            assert not any(disagreements(py,expected,shift))
            compiled=cpp(alt)
            own=disagreements(compiled,cpp_source,shift)
            sealed=disagreements(compiled,expected,shift)
            if any(own) or any(sealed):
                failures.append(dict(row=i,option=opt,cpp_own=list(own),cpp_archived=list(sealed)))
            sessions[i][idx]=(score(alt,logits,partitions),not any(own),not any(sealed),common)
            counter["row_options"]+=1
            counter["cpp_own_pass"]+=int(not any(own))
            counter["cpp_archived_pass"]+=int(not any(sealed))
        if (i+1)%12==0:
            print(width,i+1,n,flush=True)
    for r in plans["orders"]:
        order=[names.index(k) for k in r["order"]]
        assert sorted(order)==list(range(5)) and len(r["each_row_witness"])==n
        entries=[sessions[i][idx] for i,idx in enumerate(r["each_row_witness"])]
        current=margin([e[0] for e in entries],order)
        assert current>F(2,10000) and abs(float(current)-r["minimum_adjacent_gap_lower"])<2e-8
        fallback=margin([e[0] if e[1] else original_scores[i] for i,e in enumerate(entries)],order)
        results.append(dict(order=r["order"],numpy_margin_lower=math.nextafter(float(current),-math.inf),
                            cpp_own_pass_rows=sum(e[1] for e in entries),cpp_archived_pass_rows=sum(e[2] for e in entries),
                            cpp_own_fallback_margin=math.nextafter(float(fallback),-math.inf),
                            cpp_archived_has_matching_fallback=all(e[2] or e[3] for e in entries)))
    assert len({tuple(v["order"]) for v in results})==len(results)
    return dict(width=width,inputs=archive,orders_sha256=physical.sha(order_path),counts=dict(counter),
                cpp_original_body_sha256=original_hash.hexdigest(),failures=failures,orders=results,
                numpy_minimum_margin=min(v["numpy_margin_lower"] for v in results),
                cpp_intact_orders=sum(v["cpp_own_pass_rows"]==96 for v in results),
                cpp_fallback_incompatible_orders=sum(v["cpp_own_fallback_margin"]>2e-4 for v in results))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root",type=Path,required=True)
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--zig",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--width",type=int,choices=[4,6],required=True)
    a=ap.parse_args()
    crt=ctypes.CDLL("ucrtbase.dll")
    assert np.__version__=="2.2.6" and crt.fegetround()==0 and crt._controlfp(0,0)==0x8001f
    with compiled_writer(a.source,a.zig.resolve()) as (encoder,build):
        record=run(a.width,a.raw_root,encoder)
    record["compiler"]=build
    a.out.write_text(json.dumps(record,indent=1,allow_nan=False)+"\n",encoding="utf8")
    print(a.width,record["counts"],record["numpy_minimum_margin"],record["cpp_intact_orders"],
          record["cpp_fallback_incompatible_orders"],flush=True)
