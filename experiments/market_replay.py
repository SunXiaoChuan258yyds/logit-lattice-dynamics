"""Independently reconstruct delivery tables from the small market records."""
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from market_decision import analyze, write_rows
from market_figure import plot
from market_sensitivity import aggregate, minimum, GRID
from market_verify import verify

ROOT=Path(__file__).resolve().parents[1]


def records(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def checked_close(x,y):
    if not math.isclose(float(x),float(y),rel_tol=1.e-12,abs_tol=1.e-11):
        raise ValueError(f"Different stored and rebuilt values {x!r}, {y!r}")


def sensitivity(root):
    stored=json.loads((root/"sensitivity.json").read_bytes())
    sel=json.loads((root/"selection.json").read_bytes())
    cases=list(dict.fromkeys(x["case"] for x in sel["rows"]))
    names=list(stored["candidate_sha256"])
    if "control" in names:
        names.remove("control")
    if len(names)!=5 or len(cases)!=21:
        raise ValueError("Wrong candidate count")
    names=list(stored["external_mean"])
    pairs=records(root/"attainable-bounds.csv")
    rep=records(root/"sensitivity-scores.csv")
    for n in names:
        for col,ref in (("external_kl","external_mean"),("local_kl","local_mean")):
            values=[float(x[col]) for x in rep if x["candidate"]==n]
            if len(values)!=168:
                raise ValueError("Incomplete teacher control")
            checked_close(math.fsum(values)/len(values),stored[ref][n])
    kinds=("outer","dyadic","permuted","replay_hi","replay_lo")
    grids={k:np.zeros((21,8,5,5),float) for k in kinds}
    seen=set()
    for x in pairs:
        i,s=cases.index(x["case"]),int(x["stratum"])
        a,b=names.index(x["a"]),names.index(x["b"])
        key=(i,s,min(a,b),max(a,b))
        if key in seen:
            raise ValueError("Duplicate attainable bound")
        seen.add(key)
        for k,lo,hi in (("outer","outer_min_lower","outer_max_upper"),("dyadic","dyadic_min_upper","dyadic_max_lower"),
                        ("permuted","permuted_min_upper","permuted_max_lower"),("replay_hi","replayed_lower","replayed_upper"),
                        ("replay_lo","replayed_upper","replayed_lower")):
            grids[k][i,s,a,b]=float(x[hi]); grids[k][i,s,b,a]=-float(x[lo])
    if len(seen)!=1680:
        raise ValueError("Missing attainable bounds")
    threshold=(168*GRID)//10000
    for source,label in (("outer","hindsight_upper"),("dyadic","hindsight_dyadic_lower"),("permuted","hindsight_fp32_permutation_lower"),("combined","hindsight_categorical_combined_lower")):
        outward=source=="outer"
        a=aggregate(grids["replay_hi" if outward else "replay_lo"],outward)
        working=np.maximum(grids["dyadic"],grids["permuted"]) if source=="combined" else grids[source]
        ans=minimum(a,aggregate(working,outward),threshold,names,cases)
        if ans["reads"]!=stored[label]["reads"]:
            raise ArithmeticError(label)
    witness=records(root/"fp32-witness.csv")
    payload=(root/"head512.bin").read_bytes()
    stride=512*12
    if len(payload)!=len(witness)*stride or len(witness)!=168:
        raise ValueError("Incomplete witness")
    for i,r in enumerate(witness):
        if hashlib.sha256(payload[i*stride:(i+1)*stride]).hexdigest()!=r["packet_sha256"]:
            raise ValueError("Witness packet identity mismatch")
    for n in names:
        checked_close(math.fsum(float(r[n]) for r in witness)/168,stored["paired_fp32_witness"]["alternative_mean"][n])
    return stored



def corpus_table(source,out):
    data=records(source/"scores.csv")
    panel=json.loads((source/"panel.json").read_bytes())["selected"]
    summary=json.loads((source/"summary.json").read_bytes())
    docs=[d["id"] for d in panel]
    names=sorted({r["candidate"] for r in data})
    methods=("dense","uniform512","grouped512","uniform32768","grouped32768")
    if len(docs)!=len(set(docs)) or len(docs)!=24 or len(names)!=5 or len(data)!=120:
        raise ValueError("Independent corpus panel is incomplete")
    cube=np.full((24,5,5),np.nan)
    for r in data:
        cube[docs.index(r["document"]),names.index(r["candidate"])]=[float(r[m]) for m in methods]
    if not np.isfinite(cube).all():
        raise ValueError("Missing independent document/candidate pair")
    means=cube.mean(axis=0)
    rng=np.random.default_rng(summary["seed"])
    draws=cube[rng.integers(0,24,(10000,24))].mean(axis=1)
    for r in records(source/"pairs.csv"):
        a,b,j=names.index(r["a"]),names.index(r["b"]),methods.index(r["reader"])
        g=draws[:,a,j]-draws[:,b,j]
        checked_close(means[a,j]-means[b,j],r["gap"])
        low,high=np.percentile(g,[2.5,97.5])
        checked_close(low,r["lower_95"]); checked_close(high,r["upper_95"])
    for j,m in enumerate(methods):
        winner=names[int(means[:,j].argmin())]
        if winner not in summary["methods"][m]["co_minimizers"]:
            raise ValueError("Different GUM winner for "+m)
        checked_close(means[names.index(winner),0]-means[:,0].min(),summary["methods"][m]["dense_regret"])
    rows=[dict(candidate=n,**dict(zip(methods,means[i].tolist()))) for i,n in enumerate(names)]
    write_rows(out/"gum-table.csv",rows)


def run(out):
    raw=ROOT/"results/market"
    dest=out/"market"
    rebuilt=analyze(raw,dest)
    canonical=json.loads((raw/"decision.json").read_bytes())
    if rebuilt!=canonical:
        # Exact binary reductions can vary slightly between NumPy builds.
        from reproduce import same
        same(rebuilt,canonical,"market")
    verify(raw)
    from market_packet_reader import replay as replay_packet_only
    if replay_packet_only(raw)!=json.loads((raw/"packet-only.json").read_bytes()):
        raise ArithmeticError("Physical-packet-only selection changed")
    from market_cross_family import replay as replay_lfm
    lfm=ROOT/"results/market_cross_family"
    if replay_lfm(lfm)!=json.loads((lfm/"summary.json").read_bytes()):
        raise ArithmeticError("Independent-family replay costs changed")
    exact_verifier=ROOT/"research/verification-cost/lfm-exact/verify.py"
    subprocess.run([sys.executable,"-B",str(exact_verifier),"--out",str(dest/"lfm-exact.json")],
                   check=True)
    forecast_verifier=ROOT/"research/verification-cost/forecast/verify.py"
    subprocess.run([sys.executable,"-B",str(forecast_verifier)],check=True)
    shared_replay=ROOT/"research/verification-cost/shared/replay.py"
    subprocess.run([sys.executable,"-B",str(shared_replay)],check=True)
    from market_fixed_order import compare
    if compare(raw)!=json.loads((raw/"fixed-orders.json").read_bytes()):
        raise ArithmeticError("Fixed-order replay controls changed")
    s=sensitivity(raw)
    source=json.loads((ROOT/"experiments/market_sources.json").read_bytes())["models"]
    for name,sha in s["candidate_sha256"].items():
        receipt=json.loads((raw/"captures"/(name+"-run.json")).read_bytes())
        if receipt["candidate"]!=name or receipt["gguf"]!=source[name] or receipt["sha256"]!=sha:
            raise ValueError("External capture identity mismatch for "+name)
    gum=ROOT/"results/market-corpus"
    gum_digest=hashlib.sha256((gum/"panel.json").read_bytes()).hexdigest()
    for name in source:
        receipt=json.loads((gum/(name+".json")).read_bytes())
        if receipt["panel_sha256"]!=gum_digest or receipt["gguf"]!=source[name]:
            raise ValueError("GUM capture identity mismatch for "+name)
    from market_seven import run as check_seven
    independent_seven=check_seven(raw)
    if json.loads(json.dumps(independent_seven))!=json.loads((raw/"seven.json").read_bytes()) or not independent_seven["seven_cannot_certify_any_candidate"]:
        raise ArithmeticError("Seven-case lower-bound record differs from its inputs")
    if s["fp32_exact_minimum"]!=rebuilt["audit"]["outward"]["greedy_certificate"]:
        raise ArithmeticError("FP32 query lower and upper certificates disagree")
    with (raw/"score-public.csv").open(encoding="utf8",newline="") as f:
        public=list(csv.DictReader(f))
    if len(public)!=840:
        raise ValueError("Missing public reader positions")
    plot(raw,out/"figures"/"market-cases.pdf")
    out_rows=[]
    for name in sorted(s["external_mean"]):
        out_rows.append(dict(candidate=name,external_teacher=s["external_mean"][name],local_teacher=s["local_mean"][name],
                             **{m:rebuilt["subgroups"]["panel"]["mean_scores"][name][m] for m in ("uniform512","grouped512","uniform32768","grouped32768")},
                             fp32_witness=s["paired_fp32_witness"]["alternative_mean"][name]))
    write_rows(dest/"market-table.csv",out_rows)
    from market_print_table import render
    paper_table=out/"paper/market-table.tex"
    render(ROOT/"results",paper_table)
    if paper_table.read_bytes()!=(ROOT/"paper/market-table.tex").read_bytes():
        # Git can check out TeX with native newlines.
        if paper_table.read_text(encoding="utf8")!=(ROOT/"paper/market-table.tex").read_text(encoding="utf8"):
            raise ValueError("Typeset market table differs from the rebuilt data")
    corpus_table(ROOT/"results/market-corpus",dest)
    for rebuilt_name,archived_name in (("market-table.csv","market-panel.csv"),("gum-table.csv","market-gum.csv")):
        if records(dest/rebuilt_name)!=records(ROOT/"tables"/archived_name):
            raise ValueError("Published CSV table differs from rebuilt records: "+archived_name)
    print("Rebuilt five-file Qwen scores, the eight-case FP32 certificate, held-out GUM scores and the independent 16-file LFM2 replay costs.")
