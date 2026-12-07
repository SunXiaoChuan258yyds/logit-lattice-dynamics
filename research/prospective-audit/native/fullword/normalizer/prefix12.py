"""Compute the 12-bit mass bound using only the authenticated affordable prefix and two candidates."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from normalizer import HERE,bounds_from_codes,digest,header_mass,header_radius,lower_mean,require,save
from panel_reader import prefix_rows


def visible(folder):
    # This public descriptor contains only commitments to paid bytes or common
    # candidate inputs. It excludes hashes of the teacher and the hidden bits.
    seal=json.loads((HERE/"prefix12-inputs.json").read_bytes())
    docs=seal["ordered_article_ids"]
    require(len(docs)==len(set(docs))==24,"Wrong document order")
    rows=[{"id":doc} for doc in docs for _ in range(4)]
    n=len(rows)
    v=seal["vocab"]
    require(n==seal["rows"]==96 and v==248320,"Wrong target panel")
    cell={"absolute_rows":list(range(n)),"prefix_bytes":{"12":seal["prefix12_read_bytes"]},
          "prefix_sha256":{"12":seal["prefix12_sha256"]}}
    # prefix_rows performs precisely one bounded read of the progressive object.
    decoded,used=prefix_rows(folder/"native/cell-0.rbp",cell,v,12,seal["meta_sha256"])
    require(used==44+n*(8+12*v//8),"Wrong paid byte count")
    candidates={}
    for name in ("rom","static"):
        p=folder/"capture"/(name+".npy")
        require(digest(p)==seal["candidate_sha256"][name],"Candidate content mismatch")
        candidates[name]=np.load(p,mmap_mode="r",allow_pickle=False)
        require(candidates[name].shape==(n,v) and candidates[name].dtype.str=="<f4","Candidate shape")
    return decoded,candidates,rows,seal


def run(folder):
    wall,cpu=time.perf_counter(),time.process_time()
    decoded,candidates,items,binding=visible(folder)
    rad=header_radius(6e-6,1e-7,binding["vocab"])
    rows=[]
    for i,((scale,h),codes) in decoded.items():
        mass=header_mass(h,rad)
        interval,anchors=bounds_from_codes(scale,codes,12,candidates["rom"][i],candidates["static"][i],{"header":mass})
        rows.append({"row":i,"document":items[i]["id"],"header_hex":np.array([scale,h],dtype="<f4").tobytes().hex(),
                     "mass_bounds":mass,"anchor_count":anchors,"signed_bounds":interval["header"]})
    mean=[lower_mean([r["signed_bounds"][i] for r in rows],i==1) for i in (0,1)]
    return {"scope":"12-bit packet-only reader","orientation":["rom","static"],"inputs":binding,
            "header_log_radius":rad,"signed_gap_interval":mean,"rows":rows,
            "cpu_seconds":time.process_time()-cpu,"wall_seconds":time.perf_counter()-wall}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report=run(a.work)
    save(a.output,report)
    print(report["signed_gap_interval"],report["inputs"]["prefix12_read_bytes"],flush=True)
