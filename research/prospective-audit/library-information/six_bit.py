"""Packet-only six-bit test of two strict orders controlling the remaining upper bound."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
NATIVE=HERE.parent/"native"
sys.path[:0]=[str(NATIVE/"fullword/normalizer"),str(NATIVE)]
from normalizer import bounds_from_codes, digest, header_mass, header_radius, lower_mean
from panel_reader import prefix_rows


def run(folder,key):
    desc=json.loads((HERE/"six-bit-inputs.json").read_bytes())
    n,v,w=desc["rows"],desc["vocab"],desc["width"]
    cell={"absolute_rows":list(range(n)),"prefix_bytes":{"6":desc["prefix_bytes"]},
          "prefix_sha256":{"6":desc["prefix_sha256"]}}
    rows,used=prefix_rows(folder/"qwen-stress/native/cell-0.rbp",cell,v,w,desc["meta_sha256"])
    a,b=key.split("-")
    arrays=[]
    for name in (a,b):
        path=folder/"qwen-stress/capture"/(name+".npy")
        assert digest(path)==desc["candidate_sha256"][name]
        arr=np.load(path,mmap_mode="r",allow_pickle=False)
        assert arr.shape==(n,v) and arr.dtype.str=="<f4"
        arrays.append(arr)
    radius=header_radius(6e-6,1e-7,v)
    intervals=[]
    for i,((s,h),codes) in rows.items():
        bounds,anchors=bounds_from_codes(s,codes,w,arrays[0][i],arrays[1][i],{"header":header_mass(h,radius)})
        intervals.append({"row":i,"bounds":bounds["header"],"peak_candidates":anchors})
    mean=[lower_mean([r["bounds"][j] for r in intervals],j==1) for j in (0,1)]
    return {"pair":[a,b],"mean":mean,"bytes":used,"inputs":desc,"header_radius":radius,"rows":intervals}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root",type=Path)
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--pair",choices=("artemis-unsloth","unsloth-rom"),action="append")
    args=ap.parse_args()
    for key in args.pair or ("artemis-unsloth","unsloth-rom"):
        path=HERE/("six-bit-"+key+".json")
        if args.raw_root:
            obj=run(args.raw_root,key)
            if args.write:
                path.write_text(json.dumps(obj,indent=1)+"\n",encoding="utf-8")
            else:
                assert obj==json.loads(path.read_bytes())
        v=json.loads(path.read_bytes())
        assert v["inputs"]==json.loads((HERE/"six-bit-inputs.json").read_bytes())
        assert v["mean"]==[lower_mean([r["bounds"][j] for r in v["rows"]],j==1) for j in (0,1)]
        print(key,v["mean"],v["bytes"],flush=True)


if __name__=="__main__":
    main()

