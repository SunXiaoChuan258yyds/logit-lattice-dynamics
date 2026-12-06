"""Independently check the finite-population results without fetching any raw logit files."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

import numpy as np

from rank_public_transfer import DATA, MANIFEST_SHA256, REV, ROOT, SOURCES, fetch_small, sha


def records(path):
    with path.open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def close(a,b,tol=2e-12):
    if not math.isclose(a,b,abs_tol=tol,rel_tol=tol):
        raise ValueError(f"numeric discrepancy: {a} against {b}")


def verify(out,cache,hub,strict_fp32=False):
    stamp=json.loads((out/"source-verification.json").read_bytes())
    released=out/"publisher-manifest.json"
    original=released if released.exists() else cache/"metadata/manifest.json"
    raw=original.read_bytes() if original.exists() else fetch_small(f"{hub}/{DATA}/raw/{REV}/manifest.json")
    if sha(raw)!=MANIFEST_SHA256:
        raise ValueError("publisher manifest digest changed")
    if not released.exists():
        released.write_bytes(raw)
    published={r["path"]:r for r in json.loads(raw)["files"]}
    files={(c,s):published[f"{src}/wiki2_r{c}.f32"] for c in range(10) for s,src in SOURCES.items()}
    if (len(stamp["cases"])!=10 or {r["case"] for r in stamp["cases"]}!=set(range(10))
            or stamp["dataset"]!=REV or stamp["total_bytes"]!=sum(r["bytes"] for r in files.values())):
        raise ValueError("missing verified cases")
    for case in stamp["cases"]:
        c=case["case"]
        if (case["rows"]!=2048 or case["bytes"]!=sum(files[c,s]["bytes"] for s in SOURCES)
                or any(case["sha256"][s]!=files[c,s]["sha256"] for s in SOURCES)):
            raise ValueError(f"publisher digest mismatch for case {c}")
    ranges=records(out/"ranges.csv")
    for (c,s),meta in files.items():
        spans=sorted((int(x["start"]),int(x["end"]),int(x["bytes"]))
                     for x in ranges if int(x["case"])==c and x["source"]==s)
        cursor=0
        for left,right,byte_count in spans:
            if left!=cursor or right<left or byte_count!=right-left+1:
                raise ValueError(f"noncontiguous source {c}/{s}")
            cursor=right+1
        if cursor!=meta["bytes"]:
            raise ValueError("incomplete source bytes")
    if sha((out/"ranges.csv").read_bytes())!=stamp["ranges_sha256"] or sha((out/"rows.csv").read_bytes())!=stamp["rows_sha256"]:
        raise ValueError("score or range table digest failed")
    rows=records(out/"rows.csv")
    if [(int(r["case"]),int(r["position"])) for r in rows]!=[(c,j) for c in range(10) for j in range(2048)]:
        raise ValueError("invalid scored population")
    truth=[float(r["dense_A"])-float(r["dense_B"]) for r in rows]
    proxy=[float(r["k512_A"])-float(r["k512_B"]) for r in rows]
    means={r["method"]:r for r in records(out/"population.csv")}
    for m,summary in means.items():
        observed=[float(r[m+"_A"])-float(r[m+"_B"]) for r in rows]
        close(statistics.mean(observed),float(summary["gap"]))
        if m.startswith("k"):
            for name in ("A","B"):
                values=np.array([float(r[m+"_"+name]) for r in rows],dtype=np.float32)
                current=values.reshape(10,2048).mean()
                stored=np.float32(summary["public_fp32_"+name])
                if not np.isfinite(stored):
                    raise ValueError("nonfinite auxiliary mean")
                if current!=stored and (strict_fp32 or stored!=np.nextafter(current,stored)):
                    raise ValueError(f"auxiliary FP32 reduction changed: {m}/{name}")
            declared=float(summary["public_fp32_A"])-float(summary["public_fp32_B"])
            if float(summary["public_fp32_gap"])!=declared:
                raise ValueError("auxiliary difference disagrees with its stored means")
            close(declared-float(summary["gap"]),float(summary["public_minus_linear"]))
    table={r["design"]:r for r in records(out/"budget-designs.csv")}
    windows=[truth[i:i+2048] for i in range(0,len(truth),2048)]
    residual=[x-y for x,y in zip(truth,proxy)]
    audit_windows=[residual[i:i+2048] for i in range(0,len(residual),2048)]
    def block_means(v):
        return [statistics.mean(v[i:i+8]) for i in range(0,len(v),8)]
    groups={
        "dense_individual":(windows,[13]*7+[12]*3),
        "mixed_individual":(audit_windows,[7]*4+[6]*6),
        "dense_contiguous":([block_means(v) for v in windows],[2]*5+[1]*5),
        "dense_eight_blocks_srs":([block_means(truth)],[8]),
        "mixed_eight_blocks_srs":([block_means(residual)],[8]),
    }
    for method,(strata,counts) in groups.items():
        variance=math.fsum(statistics.variance(xs)*(1/n-1/len(xs)) for xs,n in zip(strata,counts))/len(strata)**2
        close(math.sqrt(variance),float(table[method]["gap_analytic_rmse"]))
    for k in (512,1032):
        err=abs(float(means[f"k{k}"]["gap"])-statistics.mean(truth))
        close(err,float(table[f"sparse_k{k}_all"]["gap_analytic_rmse"]))
    with np.load(out/"budget-draws.npz",allow_pickle=False) as draws:
        if set(draws.files)!=set(table):
            raise ValueError("stored draw set mismatch")
        for name,item in table.items():
            sample=draws[name]
            if sample.shape!=(int(item["draws"]),3):
                raise ValueError("stored draw table has wrong shape")
            if np.max(abs((sample[:,0]-sample[:,1])-sample[:,2]))>1e-12:
                raise ValueError("A and B are unpaired")
            close(float(np.mean(sample[:,2]*statistics.mean(truth)>0)),float(item["p_correct"]))
    return dict(source_files=len(files),verified_bytes=sum(x["bytes"] for x in files.values()),
                contiguous_ranges=len(ranges),positions=len(rows),recomputed_population_rules=len(means),
                recomputed_rmse_designs=len(table),draw_arrays=len(table),
                full_gap_stdlib=statistics.mean(truth),status="passed")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"results/reference-storage")
    parser.add_argument("--source-cache",type=Path,default=ROOT/"build/qwen-public-transfer")
    parser.add_argument("--hub",default="https://huggingface.co")
    parser.add_argument("--strict-fp32",action="store_true",help="require bit-exact auxiliary float32 means")
    args=parser.parse_args()
    report=verify(args.out,args.source_cache,args.hub.rstrip("/"),args.strict_fp32)
    (args.out/"verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report))
