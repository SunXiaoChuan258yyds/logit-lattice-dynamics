"""Derive change in each loss and each pair gap, with storage and wall/CPU timings."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import statistics
import struct

HERE=Path(__file__).resolve().parent
def load(n):return json.loads((HERE/n).read_bytes())
def sign(x):return (x>0)-(x<0)
def comparisons():
    source=load("scores.json");timing=load("timing.json")
    docs=source["documents"];rows={c+"/"+str(r["position"]):r for c,v in docs.items() for r in v["rows"]}
    names=("dense","native","radiance");tables={}
    for a,b in combinations(names,2):
        key=a+" vs "+b
        def extremes(pairs):
            delta={k:y-x for k,(x,y) in pairs.items()}
            flips=[k for k,(x,y) in pairs.items() if sign(x)!=sign(y)]
            m=max(delta,key=lambda k:abs(delta[k]))
            return dict(count=len(delta),order_changes=flips,max_abs=abs(delta[m]),at=m,left=pairs[m][0],right=pairs[m][1])
        losses={k+"/"+n:(v["loss"][a][n],v["loss"][b][n]) for k,v in rows.items() for n in ("A","B")}
        tables[key]=dict(per_candidate_loss=extremes(losses),row_gap=extremes({k:(v["delta"][a],v["delta"][b]) for k,v in rows.items()}),
             document_gap=extremes({k:(v["delta"][a],v["delta"][b]) for k,v in docs.items()}),
             pooled_gap=source["pooled_delta"][b]-source["pooled_delta"][a])
    stream=b"".join(struct.pack("<12d",*(v["all_native_fields"][q][n] for n in source["fields"])) for v in rows.values() for q in ("A","B"))
    archive=source["native_manifest"]
    time={}
    for schedule in ("shared","separate"):
        time[schedule]={method:{k:statistics.median(r[schedule][method][k] for r in timing["rounds"]) for k in ("wall","cpu")}
                        for method in timing["rounds"][0][schedule]}
    labels=[r["native_record"]["label_active"] for r in rows.values()]
    active=[r["native_record"]["active"] for r in rows.values()]
    assert len(rows)==40 and len(stream)==40*2*12*8
    return dict(comparisons=tables,pooled_gap=source["pooled_delta"],source_output_all_fields_sha256=sha256(stream).hexdigest(),
        native_field_bits_checked_per_format=source["comparisons_per_method"],versions=source["radiance"],prices=archive["physical_bytes"],
        literal_ratio={k:v/archive["physical_bytes"]["literal"] for k,v in archive["physical_bytes"].items()},
        active=dict(min=min(active),median=statistics.median(active),max=max(active),target_outside=sum(not t for t in labels)),
        median_s=time,writer_once_s=timing["writer_s"],input_once_s=timing["input_once_s"])
if __name__=="__main__":
    o=(json.dumps(comparisons(),sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    p=HERE/"summary.json"
    if p.exists():assert p.read_bytes()==o
    else:p.write_bytes(o)
    print("40 row gaps, 10 document gaps, 1 pooled gap, 80 x 12 scalar fields")
