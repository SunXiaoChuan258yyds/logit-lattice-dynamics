"""Rebuild the paper's transfer decisions from released position and packet score arrays."""
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import numpy as np
import grouped_tail_holdout
import lfm_transfer_bootstrap
import rank_public_transfer
import reference_storage_design
import transfer_packets
import transfer_tables
import transfer_figure

ROOT=Path(__file__).resolve().parents[1]


def records(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def keep(out, path, names):
    dest=out/path.name
    dest.mkdir(parents=True,exist_ok=True)
    for name in names:
        shutil.copyfile(path/name,dest/name)
    return dest


def check_variable(folder, same):
    data=json.loads((folder/"summary.json").read_bytes())
    pairs=records(folder/"pairs.csv")
    # Inspect the exact row-variance reductions and the realized seed endpoints separately.
    for name in ("fixed","equal","variable"):
        subset=[r for r in pairs if r["method"]==name]
        if len(subset)!=data["pairs"]: raise ValueError("incomplete pair file")
        # Variance is over the specified IID random words, conditional on all observed rows.
        cond=np.sqrt(np.mean([float(r["conditional_variance"]) for r in subset]))
        same(float(cond),data["methods"][name]["conditional_pair_rms"],folder.name+"/"+name)
    return data


def run(out,same):
    source=ROOT/"results"
    work=out/"transfer-replay"
    work.mkdir(parents=True,exist_ok=True)
    for name in ("lfm-transfer","lfm-transfer-cpu"):
        original=source/name
        dest=keep(work,original,["measurements.csv"])
        for end in (False,True):
            with contextlib.redirect_stdout(io.StringIO()):
                lfm_transfer_bootstrap.run(dest,end)
            stem="selection-endpoint-512" if end else "selection"
            same(json.loads((dest/(stem+".json")).read_bytes()),json.loads((original/(stem+".json")).read_bytes()),name+"/"+stem)
    sample=source/"rank-public-transfer"
    rebuilt=keep(work,sample,["rows.csv"])
    rank_public_transfer.summarize(rebuilt,records(rebuilt/"rows.csv"))
    same(records(rebuilt/"summary.csv"),records(sample/"summary.csv"),"Qwen 640")
    for panel in ("lfm","lfm-cpu","qwen"):
        base=source/("transfer-packets-"+panel)
        answer,_,_=transfer_packets.summary(base)
        same(answer,json.loads((base/"summary.json").read_bytes()),base.name)
    population=source/"reference-storage"
    dst=keep(work,population,["rows.csv","source-verification.json"])
    reference_storage_design.run(dst,sample)
    for file in ("population.csv","budget-designs.csv","budget-ledger.csv"):
        built,stored=records(dst/file),records(population/file)
        if file=="population.csv":
            # NumPy's native FP32 reduction can differ by an ulp across CPU dispatch paths.
            # These optional reporting columns are distinct from all FP64 budget endpoints.
            for observed,archived in zip(built,stored,strict=True):
                for k in ("public_fp32_A","public_fp32_B","public_fp32_gap","public_minus_linear"):
                    x,y=observed.pop(k),archived.pop(k)
                    if x==y: continue
                    if x=="" or y=="": raise ValueError(k)
                    va,vb=map(float,(archived["A"],archived["B"]))
                    ulp=float(max(np.spacing(np.float32(va)),np.spacing(np.float32(vb))))
                    if abs(float(x)-float(y))>4*ulp: raise ValueError("FP32 reduction exceeds four source ulps: "+k)
        same(built,stored,file)
    grouped=source/"grouped-tail-holdout"
    same(grouped_tail_holdout.summary(records(grouped/"rows.csv")),
         json.loads((grouped/"summary.json").read_bytes()),"disjoint grouped-tail endpoints")
    for name in ("lfm","lfm-cpu","qwen","qwen-holdout"):
        check_variable(source/("variable-rate-"+name),same)
    transfer_tables.render(source,out)
    transfer_figure.draw(out/"figures")
    same(records(out/"figures/position-allocation.csv"),records(ROOT/"figures/position-allocation.csv"),"allocation figure")
    for path in ("tables/transfer-packets.csv","tables/transfer-storage.csv","paper/packet-results.tex","paper/population-results.tex"):
        if (out/path).read_text(encoding="utf8")!=(ROOT/path).read_text(encoding="utf8"):
            raise ValueError("paper table mismatch: "+path)
    print("Verified the LFM article decisions, Qwen sample and full population, equal-byte packets, allocation and held-out reader results.")
