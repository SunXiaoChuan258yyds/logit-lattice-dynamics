"""Post-hoc fixed-grid, byte-only correction of previously rejected witness rows."""
import argparse
import ctypes
from fractions import Fraction as F
import hashlib
import math
from pathlib import Path

import numpy as np

from physical_independent import HERE,NATIVE,compiled_writer,code_edges,waterfill,disagreements,load,project,score
from physical import certified_softmax,encode_source_row,paid_rows,sha
import json


def run(w,base,original,encoder):
    prior=load(original)
    info=load(NATIVE/"orbits/evidence/qwen-stress.json")["inputs"]
    assert prior["inputs"]==info and prior["width"]==w and prior["counts"]["original_cpp_vs_numpy_fullword_mismatches"]==0
    ordered=load(HERE/f"qwen-prefix-{w}-filled-orders.json")
    assert sha(HERE/f"qwen-prefix-{w}-filled-orders.json")==prior["orders_sha256"]
    names=sorted(info["candidate_npy"])
    inputs={}
    for name,expected in {"teacher":info["teacher_npy"],**info["candidate_npy"]}.items():
        p=base/"qwen-stress/capture"/(name+".npy")
        assert sha(p)==expected
        inputs[name]=np.load(p,mmap_mode="r",allow_pickle=False)
    teacher=inputs.pop("teacher")
    n,v=teacher.shape
    raw=paid_rows(base,w,info,(n,v))
    families={"fill":load(HERE/f"qwen-prefix-{w}-filled.json.gz")}
    if w==4:
        families["extra"]=load(HERE/"qwen-prefix-4-extra.json.gz")
    receipts=[]
    corrections={}
    for failure in prior["failures"]:
        i,opt=failure["row"],failure["option"]
        z=teacher[i]
        expected=raw[i].view("<u2")
        cpp_source=encoder(z)
        assert np.array_equal(cpp_source,expected)
        shift=16-w
        high=expected[4:]>>shift
        peak=z.max(); floor=peak-np.float32(16)
        low,up=code_edges(expected[:2].view("<f4")[0],floor,peak,np.float32(peak-100))
        low,up=low[high<<shift],up[(high<<shift)|((1<<shift)-1)]
        target=np.exp(z.astype(float)-float(peak)).sum()
        logits=[inputs[k][i].astype(float) for k in names]
        ds=[logits[0]-x for x in logits]
        old,h=project(opt,families,i,z,names,logits,ds,high,low,up,target)
        if h:assert h==hashlib.sha256(old.tobytes()).hexdigest()
        assert list(disagreements(encoder(old),cpp_source,shift))==failure["cpp_own"]
        assert not any(disagreements(np.frombuffer(encode_source_row(old),"<u2"),expected,shift))
        changed=z
        accepted=None
        tries=0
        if opt.startswith("fill-"):
            direction=families["fill"]["directions"][int(opt.split("-")[1])]
            coeffs=direction["coefficients"]
            initial=direction["rows"][i][0]
            assert initial is not None
            proj=sum(a*b for a,b in zip(coeffs,ds))
            top=np.flatnonzero(high==high.max())
            lo=low.copy();lo[top[np.argmax(proj[top])]]=peak
            order=np.argsort(-proj,kind="stable")
            for power in range(32,15,-1):
                for sign in (-1,1):
                    tries+=1
                    rho=initial+sign*2.**-power
                    candidate=waterfill(lo,up,order,peak,target,rho)
                    if candidate is None:continue
                    py=np.frombuffer(encode_source_row(candidate),"<u2")
                    if not any(disagreements(py,expected,shift)) and not any(disagreements(encoder(candidate),cpp_source,shift)):
                        accepted=rho;changed=candidate;break
                if accepted is not None:break
        # Rejects remain explicitly tagged. The fallback uses the authenticated original row.
        assert not any(disagreements(encoder(changed),cpp_source,shift))
        assert not any(disagreements(np.frombuffer(encode_source_row(changed),"<u2"),expected,shift))
        parts=[certified_softmax(x)[2] for x in logits]
        a=score(old,logits,parts); b=score(changed,logits,parts)
        deltas=[[math.nextafter(float(F(b[j][0])-F(b[k][1])-F(a[j][1])+F(a[k][0])),-math.inf)
                 for j in range(5)] for k in range(5)]
        corrections[i,opt]=[[F(v) for v in row] for row in deltas]
        receipts.append(dict(row=i,option=opt,tries=tries,accepted_rho=accepted,used_original=accepted is None,
                             original_witness_sha256=hashlib.sha256(old.tobytes()).hexdigest(),
                             admitted_row_sha256=hashlib.sha256(changed.tobytes()).hexdigest(),
                             signed_cross_entropy_change_lower=deltas))
    results=[]
    for entry,receipt in zip(ordered["orders"],prior["orders"]):
        assert entry["order"]==receipt["order"]
        ids=[names.index(k) for k in entry["order"]]
        delta=[F(0)]*4
        for i,j in enumerate(entry["each_row_witness"]):
            change=corrections.get((i,ordered["options"][j]))
            if change is not None:
                for k,(a,b) in enumerate(zip(ids,ids[1:])):
                    delta[k]+=change[a][b]
        lower=F(receipt["numpy_margin_lower"])+min(delta)/n
        results.append(dict(order=entry["order"],margin_lower=math.nextafter(float(lower),-math.inf)))
    return dict(width=w,previous_receipt_sha256=sha(original),source_prefix_sha256=info["prefixes"][str(w)],
                selected_row_repairs=receipts,orders=results,minimum_margin=min(x["margin_lower"] for x in results),
                count_above_twice_gamma=sum(F(x["margin_lower"])>F(2,10000) for x in results))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("raw-root","source","zig","original","out"):
        ap.add_argument("--"+k,type=Path,required=True)
    ap.add_argument("--width",type=int,choices=(4,6),required=True)
    a=ap.parse_args()
    crt=ctypes.CDLL("ucrtbase.dll")
    assert np.__version__=="2.2.6" and crt.fegetround()==0 and crt._controlfp(0,0)==0x8001f
    with compiled_writer(a.source,a.zig.resolve()) as (encoder,binding):
        record=run(a.width,a.raw_root,a.original,encoder)
    record["cpp"]=binding
    a.out.write_bytes((json.dumps(record,indent=1)+"\n").encode())
    print(a.width,len(record["selected_row_repairs"]),record["count_above_twice_gamma"],record["minimum_margin"])
