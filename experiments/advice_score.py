"""Rescore the reference-only advice predictions and paired essay uncertainty."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from storage_logits import MANIFESTS,ROOT


def evaluate(folder):
    result={}
    for model in MANIFESTS:
        with (folder/f"{model}-records.csv").open(encoding="utf8",newline="") as f:
            rows=list(csv.DictReader(f))
        index=json.loads((folder/f"{model}-indices.json").read_text("utf8"))
        indexed={(v["essay"],v["position"],v["case"]):v for v in index}
        if len(rows)!=1536 or len(indexed)!=384:
            raise ValueError("Unexpected advice sample")
        keys=set()
        packet_hashes={}
        for r in rows:
            key=(r["essay"],int(r["position"]),r["case"])
            record=(*key,int(r["rep"]))
            src=indexed[key]
            if record in keys or (r["full_label"]!=r["verdict"] or len(bytes.fromhex(src["index"]))!=int(r["index_bytes"])
                                  or int(r["reads"])!=len([g for g in r["groups"].split(",") if g])):
                raise ValueError("Inconsistent reader or prepared index")
            keys.add(record)
            packet_hashes.setdefault(record[:2]+record[-1:],set()).add(r["sha256"])
        if len(packet_hashes)!=384 or any(len(v)!=1 for v in packet_hashes.values()):
            raise ValueError("Budgets evaluated on different realizations")
        groups={}
        for case in ("primary","tight","loose","midrange"):
            v=sorted([r for r in rows if r["case"]==case],key=lambda r:(r["essay"],int(r["position"]),int(r["rep"])))
            docs=sorted({r["essay"] for r in v})
            if len(docs)!=48 or len(v)!=384:
                raise ValueError("Missing essays")
            pairs=np.random.default_rng(917301).integers(48,size=(4000,48))
            def arr(field):
                return np.array([int(r[field]) for r in v]).reshape(48,8)
            def summary(x, eligible=None):
                if eligible is None:
                    eligible=np.ones_like(x,dtype=bool)
                a=np.where(eligible,x,0).sum(axis=1)
                b=eligible.sum(axis=1)
                if not b.sum():
                    return None
                numerator=a[pairs].sum(axis=1)
                denominator=b[pairs].sum(axis=1)
                vals=numerator[denominator>0]/denominator[denominator>0]
                return dict(mean=float(a.sum()/b.sum()),ci95=np.quantile(vals,[.025,.975]).tolist(),n=int(b.sum()))
            labels=arr("verdict")
            reads=arr("reads")
            advice=arr("index_bytes")
            fetched=arr("read_bytes")
            packet=arr("payload_bytes")+arr("scale_bytes")
            multi=advice>1
            costs=advice+fetched
            limited=(reads<=2)&(labels!=0)
            groups[case]=dict(rows_le_seven=int((advice[:,::4]<=7).sum()),rows=96,
                majority_wrong=int((labels!=arr("majority")).sum()),guard=int((labels==0).sum()),
                correct_within_two=int(limited.sum()),nonconstant_rows=int(multi[:,::4].sum()),
                max_index_bytes=int(advice.max()),max_reads=int(reads.max()),
                reference_setup_and_compile_ms_median=float(np.median([e["setup_ms"]+e["compile_ms"] for e in index if e["case"]==case])),
                estimates={name:summary(x) for name,x in dict(bytes=costs,reads=reads,index_bytes=advice,
                    majority_error=labels!=arr("majority"),within_two=limited,downstream_fraction=costs/packet,
                    with_row_offsets=(costs+4)/packet,four_draw_amortized_fraction=(advice/4+fetched)/packet).items()},
                ambiguous={name:summary(x,multi) for name,x in dict(within_two=limited,bytes=costs,reads=reads,
                    majority_error=labels!=arr("majority"),downstream_fraction=costs/packet).items()})
        result[model]=groups
    gates={}
    for model,v in result.items():
        p=v["primary"]
        gates[model]=dict(index=p["rows_le_seven"]/96>=.99,two=p["correct_within_two"]/384>=.99,
            bytes=p["estimates"]["downstream_fraction"]["mean"]<.003,
            constant=p["majority_wrong"]/384>=.01)
    return dict(models=result,predictions=gates,unit="essay",draws=4000,seed=917301)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder",type=Path,default=ROOT/"results/advice")
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    result=evaluate(args.folder)
    path=args.folder/"summary.json"
    if args.write:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n","utf8")
    elif json.loads(path.read_text("utf8"))!=result:
        raise ValueError("Published advice summary differs from the row replay")
    print(json.dumps(result["predictions"]))
