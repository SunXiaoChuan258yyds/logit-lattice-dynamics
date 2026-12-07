"""Independent, retrospective actual stopping-time witnesses for all five candidates."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from itertools import combinations
from fractions import Fraction

import numpy as np

from forecast import HERE, REPO, ROOT, GRID, cube, actual, forecast
sys.path.insert(0,str(REPO/"experiments"))
from market_score import certificate_packet, certified_softmax, opened_bounds
from market_sensitivity import difference, coefficient_order
from rank_native_gguf import digest_file


def certify(raw, directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (ROOT/"fp32-witness.csv").open(newline="",encoding="utf8") as f:
        witness={(r["case"],int(r["position"])):r for r in csv.DictReader(f)}
    specs=json.loads((ROOT/"selection.json").read_bytes())["rows"]
    names=sorted(set(json.loads((REPO/"experiments/market_sources.json").read_bytes())["models"])-{"control"})
    runs={n:json.loads((ROOT/"captures"/(n+"-run.json")).read_bytes()) for n in names}
    streams={}
    keys=[(s["case"],s["position"]) for s in specs]
    assert len(keys)==len(set(keys))==168 and set(keys)==set(witness)
    for name in names:
        path=raw/(name+".npy")
        assert digest_file(path)==runs[name]["sha256"]
        streams[name]=np.load(path,mmap_mode="r",allow_pickle=False)
        assert streams[name].shape==(168,248320) and streams[name].dtype==np.dtype("<f4")
        assert [(doc["case"],pos) for doc in runs[name]["documents"] for pos in doc["positions"]]==keys
    packet=np.fromfile(ROOT/"head512.bin",dtype=[("id","<u4"),("tick","<u8")]).reshape(168,512)
    rows=[]
    for i,spec in enumerate(specs):
        c,pos=spec["case"],spec["position"]
        rec=witness[c,pos]
        ref=np.load(raw/spec["npy"],allow_pickle=False)
        assert ref.dtype==np.dtype("<f4") and ref.size==248320
        assert hashlib.sha256(ref.tobytes()).hexdigest()==rec["original_f32_sha256"]
        assert hashlib.sha256(packet[i].tobytes()).hexdigest()==rec["packet_sha256"]
        z=ref[:248070]
        q={n:stream[i,:248070].astype(np.float64) for n,stream in streams.items()}
        movable=np.flatnonzero(z<z[int(packet[i][-1]["id"])])
        d,rem=difference(q["artemis"],q["unsloth"])
        target=movable[coefficient_order(d[movable],None if rem is None else rem[movable])]
        source=movable[np.argsort(z[movable],kind="stable")]
        alt=ref.copy()
        alt[target]=ref[source]
        assert hashlib.sha256(alt.tobytes()).hexdigest()==rec["alternative_f32_sha256"]
        expected=packet[i].tobytes()
        assert certificate_packet(z,512).tobytes()==expected
        assert certificate_packet(alt[:248070],512).tobytes()==expected
        cp=certified_softmax(alt[:248070])
        partitions={n:certified_softmax(v)[2] for n,v in q.items()}
        for a,b in combinations(names,2):
            low,high=opened_bounds(cp,q[a],q[b],partitions[a],partitions[b])
            rows.append(dict(case=c,stratum=spec["stratum"],position=pos,a=a,b=b,lower=low,upper=high))
        if (i+1)%32==0: print("Enclosed",i+1,"permuted rows",flush=True)
    out=directory/"alternative-opened.csv"
    with out.open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(rows)
    return out


def report(out, directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (ROOT/"contrasts.csv").open(newline="",encoding="utf8") as f:
        keys=[(r["case"],r["a"],r["b"]) for r in csv.DictReader(f)]
    cases=sorted({r[0] for r in keys}); names=sorted({r[j] for r in keys for j in (1,2)})
    u=cube(ROOT/"contrasts.csv",cases,names)
    orig=cube(ROOT/"opened-bounds.csv",cases,names)
    alt=cube(out,cases,names)
    w=(u+u.transpose(0,2,1)).max(axis=(1,2))
    order=sorted(range(len(cases)),key=lambda i:(-int(w[i]),cases[i]))
    u,orig,alt=u[order],orig[order],alt[order]
    tau=Fraction(168*GRID,10000)
    rows=[]
    def crossing(replies, t):
        result=[]
        for k in (t-1,t):
            rem=u[k:].sum(axis=0)
            lower=rem-replies[:k].sum(axis=0).T
            upper=rem+replies[:k].sum(axis=0)
            result.append(dict(reads=k,lower_ticks=int(lower.max(axis=1).min()),
                               upper_ticks=int(upper.max(axis=1).min()),denominator=168*GRID))
        return result
    for s in (0,3,5,7):
        hybrid=np.concatenate((orig[:s],alt[s:]))
        original=actual(u,orig,tau); alternative=actual(u,hybrid,tau)
        assert original[0]==original[1] and alternative[0]==alternative[1]
        f=forecast(u,orig[:s],tau)
        rows.append(dict(pilot=s,first_cases=[cases[i] for i in order[:s]],lower=f[0],upper=f[1],
                         original=original[0],permuted_rest=alternative[0],
                         original_crossing=crossing(orig,original[0]),
                         permuted_crossing=crossing(hybrid,alternative[0])))
    result=dict(alternative_opened_sha256=digest_file(out),physical_witness_sha256=digest_file(ROOT/"fp32-witness.csv"),
        packet_sha256=digest_file(ROOT/"head512.bin"),candidate_order=names,rows=rows)
    (directory/"physical.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
    return result


if __name__=="__main__":
    from argparse import ArgumentParser
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,default=REPO/"build/q35-market")
    parser.add_argument("--output",type=Path,default=Path("reproduced/verification-cost/forecast"))
    parser.add_argument("--replay-archive",action="store_true")
    args=parser.parse_args()
    path=HERE/"alternative-opened.csv" if args.replay_archive else certify(args.raw,args.output)
    result=report(path,args.output)
    print(json.dumps(result["rows"][-1],indent=2))
