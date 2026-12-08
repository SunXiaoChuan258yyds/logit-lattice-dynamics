"""Offline integrity and outcome replay, requiring only the checked-in receipts."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(n):return json.loads((HERE/n).read_bytes())
def digest(n):return hashlib.sha256((HERE/n).read_bytes()).hexdigest()
def main():
    frame=read("frame.json");pred=read("predictions.json");blind=read("decisions.json");out=read("reveal.json")
    assert pred["frame_sha256"]==digest("frame.json") and pred["teacher_receipt_sha256"]==digest("teacher-rows.json")
    counts=Counter(); pooled=[];errs=[];yp=[];yt=[]
    for role in ("A","B","teacher"):
        cap=read(role+"-rows.json");assert cap["frame_sha256"]==digest("frame.json") and len(cap["rows"])==40
        for row in cap["rows"]:
            case=frame["docs"][row["case"]];i=row["scored_index"];r=row["physical_index"];size=4*frame["actual_cols"]
            assert i in case["positions"] and r==i+case["files"][role]["row_offset"] and row["bytes"]==[r*size,(r+1)*size-1]
    for case,doc in frame["docs"].items():
        idxs=sorted(range(2048),key=lambda i: hashlib.sha256(f"flash-next-wiki-v1|{case}|{i}".encode()).digest())[:4]
        assert doc["positions"]==sorted(idxs)
        now=pred["docs"][case]
        assert len({p["bytes"] for p in now["packets"].values()})==1 and now["packets"]["pure"]["bytes"]==44+4*pred["stride"]
        vals=[]
        for ref,cert in zip(out["docs"][case]["rows"],blind["docs"][case]["rows"]):
            assert ref["position"]==cert["position"] and ref["position"] in idxs
            delta=ref["A"]-ref["B"];assert delta==ref["delta_A_minus_B"]
            for lo,hi in cert["bounds"].values():assert lo<=delta<=hi
            errs.extend(abs(ref[k]-ref["official_"+k]) for k in ("A","B"))
            vals.append(delta)
        d=math.fsum(vals)/4;pooled.extend(vals)
        assert d==out["docs"][case]["sample_delta"]
        for name,c in blind["docs"][case]["decisions"].items():
            lo,hi=c["bound"];assert lo<=d<=hi
            eligible=[k for k,cost in (("A",hi),("B",-lo)) if cost<=.0001]
            assert eligible==c["eligible"]
            counts[name]+=bool(eligible)
        yp.append(math.fsum(now["tail_mass"])/4<=.0001)
        yt.append(bool(blind["docs"][case]["decisions"]["pure"]["eligible"]))
    assert dict(counts)==out["document_releases"] and sum(x==y for x,y in zip(yp,yt))==out["prediction"]["teacher_rule"]["correct"]
    assert len(pooled)==40 and math.fsum(pooled)/40==out["pooled_delta"]
    assert max(errs)==out["dense_KL_max_abs_difference_from_original"] and len(errs)==80
    for decision in blind["pooled"].values():assert decision["bound"][0]<=out["pooled_delta"]<=decision["bound"][1]
    print("40 selected positions, 120 ranges, 80 dense losses and 5 paid readers verified")
if __name__=="__main__":main()
