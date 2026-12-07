"""Choose a provisional incumbent using only the 6144-byte certificate rows and candidate logits."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from market_sensitivity import digest_file
from market_certificates import strict

NAMES=("artemis","importance","rom","static","unsloth")
N=168
VOCAB=248070
K=512
DEN=1<<40


def choose(rows):
    from math import fsum
    means={n:fsum(v[n] for v in rows)/len(rows) for n in NAMES}
    return means,sorted(NAMES,key=lambda n:(means[n],n))


def score(root,records):
    data=(records/"head512.bin").read_bytes()
    dtype=np.dtype([("id","<u4"),("ticks","<u8")])
    packet=np.frombuffer(data,dtype=dtype).reshape((N,K))
    selected=json.loads((records/"selection.json").read_bytes())["rows"]
    output=[{"case":r["case"],"stratum":r["stratum"],"position":r["position"]} for r in selected]
    for name in NAMES:
        path=root/(name+".npy")
        receipt=json.loads((root/(name+"-run.json")).read_bytes())
        if digest_file(path)!=receipt["sha256"]:
            raise ValueError("Unverified candidate input "+name)
        all_logits=np.load(path,mmap_mode="r",allow_pickle=False)
        if all_logits.shape!=(N,248320) or all_logits.dtype!=np.dtype("<f4"):
            raise ValueError("Unexpected output array")
        for i,entry in enumerate(packet):
            ids=entry["id"].astype(np.int64)
            ticks=entry["ticks"]
            if len(set(ids))!=K or not (0<=ids.min()<=ids.max()<VOCAB):
                raise ValueError("Invalid head IDs")
            mass=sum(map(int,ticks))
            if mass>DEN:
                raise ValueError("Invalid total head mass")
            p=ticks.astype(float)/DEN
            remaining=(DEN-mass)/DEN
            flat=remaining/(VOCAB-K)
            z=all_logits[i,:VOCAB].astype(float)
            c=float(z.max());z-=c
            # Constant logit shifts cancel. For all candidates use exactly
            # the same normalized probability vector reconstructed from the ticks.
            cross=np.log(np.exp(z).sum())-(flat*z.sum()+(p-flat)@z[ids])
            output[i][name]=float(cross)
    with (records/"packet-only-scores.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(output)


def replay(records):
    with (records/"packet-only-scores.csv").open(encoding="utf8",newline="") as f:
        rows=[{**r,**{n:float(r[n]) for n in NAMES}} for r in csv.DictReader(f)]
    if len(rows)!=N or len({(r["case"],r["position"]) for r in rows})!=N:
        raise ValueError("Wrong physical point-score rows")
    means,order=choose(rows)
    cases=sorted({r["case"] for r in rows})
    cert=strict(records,cases,list(NAMES),order[0])
    return dict(head_sha256=hashlib.sha256((records/"head512.bin").read_bytes()).hexdigest(),
                bytes=N*K*12,unit="cross entropy in nat/token",scores=means,order=order,
                gamma_first=cert["greedy_certificate"],greedy_order=cert["greedy_order"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture",type=Path,help="Regenerate the point scores from the candidate arrays")
    parser.add_argument("--records",type=Path,default=Path("results/market"))
    args=parser.parse_args()
    if args.capture:score(args.capture,args.records)
    result=replay(args.records)
    (args.records/"packet-only.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print(result["order"],result["gamma_first"])
