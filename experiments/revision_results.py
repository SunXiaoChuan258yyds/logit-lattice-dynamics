"""Recompute the finite and prospective decision panels using released data on CPU."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import decision_radius
import finite_panel
import transfer_check
import transfer_score
import transfer_table

ROOT=Path(__file__).resolve().parents[1]
MODELS=(("OPT-125m","transfer"),("Pythia-1B","transfer-1b"))
ORDINARY=("bf16_natural","bf16_center","fp16_natural","fp16_center")
STRESS=("bf16_plus128","bf16_plus512","bf16_minus512","bf16_plus1024","fp16_plus512")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_transfer_panel(path, metadata, expected_docs):
    """Bind the native observations to the archived texts, positions and file digest."""
    if hashlib.sha256(path.read_bytes()).hexdigest()!=metadata["observations_sha256"]:
        raise ValueError(f"Observation hash mismatch for {path}")
    with gzip.open(path,"rt",encoding="utf8",newline="") as stream:
        positions={(r["doc"],int(r["position"])) for r in csv.DictReader(stream)}
    expected={(doc,k) for doc in expected_docs for k in range(8,129,8)}
    if positions!=expected or metadata["short_documents"]!=0:
        raise ValueError(f"Document or position mismatch for {path}")
    document_digest=hashlib.sha256("\n".join(sorted(expected_docs)).encode()).hexdigest()
    if document_digest!=metadata["document_ids_sha256"]:
        raise ValueError(f"Document hash mismatch for {path}")


def check_radius_panel(records):
    expected={(model,origin) for model in ("14m","70m") for origin in ("raw","weighted")}
    if {(r["model"],r["origin"]) for r in records}!=expected:
        raise ValueError("Missing or extra retrospective radius group")
    for model in ("14m","70m"):
        with gzip.open(ROOT/f"forecasts/coupling/{model}.csv.gz","rt",encoding="utf8",newline="") as f:
            eligible={(r["doc"],r["position"]) for r in csv.DictReader(f)}
        for origin in ("raw","weighted"):
            selected=[(r["doc"],r["position"]) for r in records if r["model"]==model and r["origin"]==origin]
            if len(eligible)!=192 or len(selected)!=192 or set(selected)!=eligible:
                raise ValueError(f"Radius panel differs from committed contexts for {model}/{origin}")


def plot(rows,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels=(("BF16","BF16 centered","FP16","FP16 centered"),
            ("BF16 +128","BF16 +512","BF16 −512","BF16 +1024","FP16 +512"))
    with plt.rc_context({"font.size":8,"font.family":"DejaVu Sans","axes.spines.top":False,
                         "axes.spines.right":False}):
        fig, axes=plt.subplots(1,2,figsize=(6.75,2.6),layout="constrained")
        for ix,(ax,ops,title) in enumerate(zip(axes,(ORDINARY,STRESS),
                             ("A   Ordinary output heads","B   Imposed common offsets"))):
            unit=1000 if ix==0 else 1
            for j,(model,_) in enumerate(MODELS):
                v={row["operation"]:row for row in rows if row["model"]==model}
                y=np.arange(len(ops))+(j-.5)*.26
                m=np.array([v[k]["mean"]*unit for k in ops])
                lo=np.array([v[k]["lower"]*unit for k in ops])
                hi=np.array([v[k]["upper"]*unit for k in ops])
                ax.errorbar(m,y,xerr=[m-lo,hi-m],fmt=["o","s"][j],ms=4,capsize=2,
                            color=["#176181","#a34422"][j],label=model,lw=1)
            ax.axvline(.002*unit,ls=":",color="#585c5d",lw=.9,label="Budget")
            ax.set_yticks(np.arange(len(ops)),labels[ix])
            ax.invert_yaxis()
            ax.set_title(title,fontsize=9,loc="left",fontweight="bold")
            ax.set_xlabel("Excess CE ("+("milli" if ix==0 else "")+"nats/target)")
            ax.grid(axis="x",alpha=.18)
            if ix:
                ax.set_xscale("log")
                ax.set_xlim(.00095,3)
            else:
                ax.axvline(0,lw=.7,color="#9a9c9d")
                ax.legend(frameon=False,fontsize=7,loc="upper center",bbox_to_anchor=(.52,-.20),ncol=3)
        fig.savefig(out,dpi=300,metadata={"Software":"revision_results.py"})
        plt.close(fig)


def run(out,same):
    tables,figs=out/"tables",out/"figures"
    for folder in (tables,figs):
        folder.mkdir(exist_ok=True,parents=True)
    path=ROOT/"results/decision-radius"
    with (path/"rows.csv").open(encoding="utf8") as f:
        radius_records=list(csv.DictReader(f))
    check_radius_panel(radius_records)
    radius=decision_radius.rescore(radius_records)
    same(radius,read(path/"summary.json"),"conditional label radii")
    finite=finite_panel.summarize(ROOT/"results/finite-center/rows.csv.gz")
    stats={"finite":finite,"radius":radius}
    rows=[]
    cal_docs=set(read(ROOT/"forecasts/origin/distilgpt2.json")["cal_docs"])
    with gzip.open(ROOT/"results/origin/distilgpt2.csv.gz","rt",encoding="utf8",newline="") as f:
        test_docs={r["doc"] for r in csv.DictReader(f)}
    if len(cal_docs)!=64 or len(test_docs)!=128 or cal_docs & test_docs:
        raise ValueError("Original calibration and test panels must contain 64 and 128 disjoint documents")
    for model,panel in MODELS:
        cal=ROOT/"forecasts"/panel
        recorded=ROOT/"results"/panel
        fit=read(cal/"predictions.json")
        check_transfer_panel(cal/"calibration.csv.gz",fit["provenance"],cal_docs)
        check_transfer_panel(recorded/"heldout.csv.gz",read(recorded/"run.json"),test_docs)
        forecast=transfer_score.predict(cal/"calibration.csv.gz")
        same(forecast,fit["predictions"],panel+" lock")
        measured=transfer_score.evaluate(forecast,recorded/"heldout.csv.gz")
        same(measured,read(recorded/"summary.json"),panel+" held out")
        transfer_check.check(ROOT,panel)
        fig_label="opt-transfer" if panel=="transfer" else "pythia-1b-transfer"
        fulltex=transfer_table.render(forecast,measured,model,fig_label)
        source=ROOT/"paper"/(panel+"-table.tex")
        if fulltex.strip()!=source.read_text(encoding="utf8").strip():
            raise ValueError("Reconstructed table differs from "+source.name)
        for k in ORDINARY+STRESS:
            cell=measured["operations"][k]
            lo,hi=cell["hard_interval"]
            rows.append(dict(model=model,operation=k,mean=cell["hard"],lower=lo,upper=hi))
        stats[panel]=measured["groups"]
    same(stats,read(ROOT/"tables/revision.json"),"released revision table")
    (tables/"revision.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n",encoding="utf8")
    with (figs/"decision-data.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (ROOT/"figures/decision-data.csv").open(encoding="utf8",newline="") as reference:
        same(rows,list(csv.DictReader(reference)),"released decision figure data")
    plot(rows,figs/"decision.png")
    print("Verified finite bounds, label sensitivity and both locked native transfer panels.")
