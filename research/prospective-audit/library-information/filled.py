"""Reallocate tail mass inside purchased code intervals and certify joint Qwen rankings."""
import argparse
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

import extend
import mixed
import physical

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(physical.NATIVE/"fullword"), str(physical.NATIVE/"orbits")]
from redistribute import code_edges, waterfill


def capture(width,base,cs):
    orbit=physical.read(physical.NATIVE/"orbits/evidence/qwen-stress.json")["inputs"]
    arr={}
    names=sorted(orbit["candidate_npy"])
    for name,expected in {"teacher":orbit["teacher_npy"],**orbit["candidate_npy"]}.items():
        path=base/"qwen-stress/capture"/(name+".npy")
        assert physical.sha(path)==expected
        arr[name]=np.load(path,mmap_mode="r",allow_pickle=False)
    zs=arr.pop("teacher")
    n,v=zs.shape
    raw=physical.paid_rows(base,width,orbit,(n,v))
    result=[{"coefficients":list(q),"rows":[]} for q in cs]
    shift=16-width
    for i,z in enumerate(zs):
        peak=z.max()
        floor=np.float32(peak-16)
        assert z.min()<=floor
        header=raw[i,:8].tobytes()
        scale=raw[i,:4].view("<f4")[0]
        high=raw[i,8:].view("<u2")>>shift
        cut_lo,cut_hi=code_edges(scale,floor,peak,np.float32(peak-100))
        lower,upper=cut_lo[high<<shift],cut_hi[(high<<shift)|((1<<shift)-1)]
        eligible=np.flatnonzero(high==(1<<width)-1)
        target=np.exp(z.astype(float)-float(peak)).sum()
        logits=[np.asarray(arr[name][i],dtype=float) for name in names]
        assert all(abs(a).max()<512 for a in logits)
        parts=[physical.certified_softmax(a)[2] for a in logits]
        ds=[logits[0]-a for a in logits]
        for rec in result:
            proj=sum(w*d for w,d in zip(rec["coefficients"],ds))
            order=np.argsort(-proj,kind="stable")
            j=eligible[np.argmax(proj[eligible])]
            lo=lower.copy()
            lo[j]=peak
            alt=z
            accepted=None
            for rho in (0.,-2**-26,2**-26,-2**-23,2**-23,-2**-21,2**-21,-2**-20,2**-20):
                proposal=waterfill(lo,upper,order,peak,target,rho)
                if proposal is None:
                    continue
                enc=physical.encode_source_row(proposal)
                if enc[:8]==header and np.array_equal(np.frombuffer(enc,"<u2",offset=8,count=v)>>shift,high):
                    alt=proposal
                    accepted=rho
                    break
            if accepted is None:
                assert physical.encode_source_row(z)==raw[i].tobytes()
            pp,rel,_=physical.certified_softmax(alt)
            assert float(alt.max())-float(alt.min()) < 511
            scores=[[0.,0.]]
            for jj,d in enumerate(ds[1:],1):
                expected=physical.pair_sum(pp*d)
                error=2*rel*(float(abs(d).max())+1)+2**-37
                scores.append([math.nextafter(expected+(parts[jj][0]-parts[0][1])-error,-math.inf),
                               math.nextafter(expected+(parts[jj][1]-parts[0][0])+error,math.inf)])
            rec["rows"].append([accepted,hashlib.sha256(alt.tobytes()).hexdigest(),scores])
    return {"width":width,"names":names,"prefix_sha256":orbit["prefixes"][str(width)],"directions":result}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root",type=Path)
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--width",type=int,choices=(4,6),required=True)
    args=ap.parse_args()
    w=args.width
    path=HERE/f"qwen-prefix-{w}-filled.json.gz"
    base_info,opts,a=extend.inputs(4) if w==4 else mixed.load(6)
    n=len(base_info["names"])
    if args.raw_root:
        if args.write:
            cs=[np.eye(n)[j]-np.eye(n)[i] for i,j in itertools.permutations(range(n),2)]
            if w==4:
                other=json.loads(gzip.decompress((HERE/"qwen-prefix-4-extra.json.gz").read_bytes()))
                cs+=[v["coefficients"] for v in other["directions"]]
        else:
            cs=[v["coefficients"] for v in json.loads(gzip.decompress(path.read_bytes()))["directions"]]
        obj=capture(w,args.raw_root,cs)
        if args.write:
            path.write_bytes(gzip.compress(json.dumps(obj,separators=(",",":")).encode("ascii"),mtime=0))
        else:
            assert obj==json.loads(gzip.decompress(path.read_bytes()))
    obj=json.loads(gzip.decompress(path.read_bytes()))
    assert obj["names"]==base_info["names"] and obj["prefix_sha256"]==base_info["prefix_sha256"]
    extra=np.asarray([[r[2] for r in rec["rows"]] for rec in obj["directions"]]).transpose(1,0,2,3)
    keys=opts+[f"fill-{i}" for i in range(extra.shape[1])]
    hashes=[base_info["rows_gz_sha256"]]
    if w==4:
        hashes.append(physical.sha(HERE/"qwen-prefix-4-extra.json.gz"))
    hashes.append(physical.sha(path))
    info={**base_info,"rows_gz_sha256":hashlib.sha256(b"".join(bytes.fromhex(h) for h in hashes)).hexdigest()}
    source=(info,keys,np.concatenate((a,extra),axis=1))
    output=HERE/f"qwen-prefix-{w}-filled-orders.json"
    if args.write:
        found=mixed.make(w,True,source)
        output.write_text(json.dumps(found,separators=(",",":"))+"\n",encoding="utf-8")
    mixed.verify(json.loads(output.read_bytes()),source)


if __name__=="__main__":
    main()

