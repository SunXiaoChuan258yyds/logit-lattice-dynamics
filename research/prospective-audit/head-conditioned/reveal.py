"""Open four dense teachers only after the prediction commit, and replay the released native fractional baseline."""
import argparse
import io
import math
import struct
import sys
from pathlib import Path

import numpy as np

from reader import HERE, PUBS, canonical, digest, intervals, safe_hash
from native_intervals import bound, candidate_contrast, weights
from market_score import certified_softmax
from verified_storage import pair_sum


PREDICT="699d72d234208dbfd899e0bcfc8dabdcd0e0657fea47119989766fa98ebb5e1f"


def perform():
    import json
    import subprocess
    locked=subprocess.check_output(["git","-C",str(HERE),"show",
        "3f11073f61f1dd866b54902da4593f1d3fc828f3:research/prospective-audit/head-conditioned/predictions.json"])
    if digest(locked)!=PREDICT:raise ValueError("Prediction Git object differs")
    preds=json.loads(safe_hash(HERE/"predictions.json",PREDICT))["rows"]
    teachers=json.loads((HERE/"teacher-packets.json").read_bytes())["models"]["teacher"]["rows"]
    candidates=json.loads((HERE/"candidate-rows.json").read_bytes())["models"]
    table=[]
    for idx,row in enumerate(teachers):
        name=row["document"]
        z=np.load(io.BytesIO(safe_hash(HERE/"data"/row["row"],row["row_sha256"])),allow_pickle=False)
        p,ep,_=certified_softmax(z)
        cs={}
        for pub in PUBS:
            rr=candidates[pub]["rows"][idx]
            cs[pub]=np.load(io.BytesIO(safe_hash(HERE/"data"/rr["row"],rr["row_sha256"])),allow_pickle=False)
        for v in [r for r in preds if r["document"]==name]:
            bits=v["bits"];entry=row["bits"][str(bits)];b=safe_hash(HERE/"data"/entry["file"],entry["paid_sha256"])[:-4]
            a,k=v["pair"]
            d,off=candidate_contrast(cs[a],cs[k])
            wlo,whi=weights(b,len(z),bits)
            native=bound(d,off,wlo,whi)
            term=pair_sum(p*d)
            err=float(ep*np.ptp(d)+2**-35*(1+max(abs(d))))
            dense=(math.nextafter(term+off[0]-err,-math.inf),math.nextafter(term+off[1]+err,math.inf))
            if v["paid_bounds"][0]>dense[0] or v["paid_bounds"][1]<dense[1]:
                raise ValueError("Paid enclosure disagrees with dense "+name)
            if native[0]>dense[0] or native[1]<dense[1]:
                raise ValueError("Native enclosure disagrees with dense "+name)
            # Feasible independent-code intervals. Clip the zero classes at a finite interior point.
            l,u=intervals(b,len(z),bits)
            lower=np.where(np.isfinite(l),l,-60.)
            def witness(op):
                # Actual feasible real exponential weights, checked by the independent certified softmax routine.
                t=np.where(op(d+(off[0]+off[1])/2,0),u,lower)
                # Round each chosen boundary INTO its interval before invoking certified_softmax.
                t32=t.astype("<f4")
                t32=np.where(t32.astype(float)<lower,np.nextafter(t32,np.float32(np.inf)),t32)
                t32=np.where(t32.astype(float)>u,np.nextafter(t32,np.float32(-np.inf)),t32)
                if not np.all((lower<=t32)&(t32<=u)):raise ValueError("Invalid independent-box witness")
                pp,epp,_=certified_softmax(t32)
                center=pair_sum(pp*d);pad=epp*np.ptp(d)+2**-35*(1+max(abs(d)))
                return [math.nextafter(center+off[0]-pad,-math.inf),math.nextafter(center+off[1]+pad,math.inf)]
            wm,wp=witness(np.less),witness(np.greater)
            table.append({"document":name,"bits":bits,"pair":[a,k],"paid":v["paid_bounds"],"dense":dense,
                          "registered_native":native,"box_low_witness":wm,"box_high_witness":wp})
    def wins(v):
        return v[0]>.0001 or v[1]<-.0001
    summary=[]
    for b in (4,6,8):
        s=[q for q in table if q["bits"]==b]
        added=[q for q in s if wins(q["paid"]) and not wins(q["registered_native"])]
        summary.append({"bits":b,"total":len(s),"native":sum(wins(q["registered_native"]) for q in s),
                        "paid":sum(wins(q["paid"]) for q in s),"dense_material":sum(wins(q["dense"]) for q in s),
                        "added_count":len(added),"added_both_box_orientations":sum(q["box_low_witness"][1]<-.0001 and
                            q["box_high_witness"][0]>.0001 for q in added)})
    return {"frozen_predictions":PREDICT,"prediction_commit":"3f11073f61f1dd866b54902da4593f1d3fc828f3",
            "counts":summary,"decisions":table}


if __name__=="__main__":
    import json
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--verify",action="store_true");a=p.parse_args()
    doc=perform()
    out=HERE/"outcomes.json";b=canonical(doc)
    if a.verify:
        if out.read_bytes()!=b:raise ValueError("Outcomes differ")
    else:
        with out.open("xb") as f:f.write(b)
    print(digest(b),json.dumps(doc["counts"]))
