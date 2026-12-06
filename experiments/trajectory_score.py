"""Build paired document estimates and the trajectory table from archived row measurements."""
import argparse
import json
from pathlib import Path

import numpy as np

from trajectory import CENTERS, PREDICTORS, ROOT, STEPS, read_csv, write_json


def summarize():
    forecast=ROOT/"forecasts/trajectory"
    results=ROOT/"results/trajectory"
    fm,rm=[json.loads((f/"manifest.json").read_text()) for f in (forecast,results)]
    predictions=json.loads((forecast/"predictions.json").read_text())
    cal,rows=[read_csv(f/"rows.csv.gz") for f in (forecast,results)]
    assert len(cal)==8*32*8*4 and len(rows)==8*64*8*4 and not set(fm["documents"])&set(rm["documents"])
    docs=rm["documents"]
    rng=np.random.default_rng(652741)
    indices=rng.integers(len(docs),size=(4000,len(docs)))
    def interval(x,alpha=.05):
        lo,hi=np.quantile(x[indices].mean(1),[alpha/2,1-alpha/2])
        return [float(x.mean()),float(lo),float(hi)]
    def vectors(sel,field):
        return np.array([np.mean([float(r[field]) for r in sel if r["doc"]==d]) for d in docs])
    forecast_error={k:[] for k in PREDICTORS}
    report=dict(cells={},adjacent_raw_hard={},predictions=predictions)
    previous=None
    for s in STEPS:
        step=str(s)
        calraw=[r for r in cal if r["step"]==step and r["center"]=="raw"]
        for k in PREDICTORS:
            val=0 if k=="zero" else np.mean([float(r["hard" if k=="labeled" else k]) for r in calraw])
            assert abs(val-predictions[step][k])<1e-10
        report["cells"][step]={}
        for center in CENTERS:
            subset=[r for r in rows if r["step"]==step and r["center"]==center]
            assert len({(x["doc"],x["position"]) for x in subset})==64*8
            cert=np.array([float(x["certificate"]) for x in subset])
            kl=np.array([float(x["kl"]) for x in subset])
            assert np.all(kl<=cert+1e-10) and np.all(kl>=-1e-10)
            v=vectors(subset,"hard")
            row={"kl":interval(vectors(subset,"kl")),"hard":interval(v),
                 "U":float(cert.mean()),"certified_rows":int((cert<=.002).sum()),
                 "max_kl_minus_U":float((kl-cert).max())}
            report["cells"][step][center]=row
            if center=="raw":
                for k in PREDICTORS:
                    forecast_error[k].append(abs(float(v.mean())-predictions[step][k]))
                if previous is not None:
                    delta=v-previous
                    report["adjacent_raw_hard"][step]={"pointwise":interval(delta),"bonferroni":interval(delta,.05/7)}
                previous=v
    report["mae"]={k:float(np.mean(v)) for k,v in forecast_error.items()}
    report["stepwise_absolute_errors"]=forecast_error
    report["predicted_first_above"]={k:next((s for s in STEPS if predictions[str(s)][k]>.10),None) for k in PREDICTORS}
    raw=[report["cells"][str(s)]["raw"]["hard"] for s in STEPS]
    report["first_point_above"]=next((s for s,(v,_,_) in zip(STEPS,raw) if v>.10),None)
    report["first_lower_above"]=next((s for s,(_,lo,_) in zip(STEPS,raw) if lo>.10),None)
    j=report["first_lower_above"]
    report["first_confirmed_grid_crossing"]=j if j is not None and all(hi<.1 for s,(_,_,hi) in zip(STEPS,raw) if s<j) else None
    return report


def paper(r):
    cell=r["cells"]
    text=[r"\paragraph{Terminal BF16 across a public pretraining run.}",
          r"Salishev et al. reported large common logit offsets and BF16 degradation on WikiText-2 at the final Pythia-70m checkpoint \citep[Table~S7]{salishev2026compilation}. Our earlier EWT test-partition pilot also showed a large terminal casting effect at that state. We followed the public training run through eight saved states on new EWT train-partition documents. Each state used the same 32 calibration and 64 held-out documents, eight original next tokens per document. We cast the terminal FP32 logits to BF16. In the three centered variants we subtracted the center in FP64 and rounded the residual directly to BF16. Softmax and scoring used FP64.",
          r"\begin{table*}[t]\centering\small",
          r"\caption{Pythia-70m terminal BF16. Raw cast minus clean hard-target loss in nats/token, with paired document bootstrap intervals. KL is from the clean distribution to the cast distribution. The final column counts the 512 held-out rows where the weighted-center bound alone certifies KL at most 0.002.}\label{tab:trajectory}",
          r"\begin{tabular}{rrrrr}\toprule",
          r"Step & Raw hard loss [95\%] & Raw KL & Centered KL & Certified \\\midrule"]
    for s in STEPS:
        c=cell[str(s)]
        v,lo,hi=c["raw"]["hard"]
        text.append(f"{s:,} & {v:+.4f} [{lo:+.4f}, {hi:+.4f}] & {c['raw']['kl'][0]:.5f} & {c['weighted']['kl'][0]:.6f} & {c['weighted']['certified_rows']}/512 "+r"\\")
    text.extend([r"\bottomrule\end{tabular}\end{table*}"])
    cross=r["first_confirmed_grid_crossing"]
    if cross is not None:
        text.append(f"Among the saved checkpoints, step {cross:,} first exceeded +0.10 with a lower confidence endpoint above the threshold and all earlier upper endpoints below it.")
    else:
        text.append("The sampled intervals did not resolve a unique first crossing of +0.10 nat/token.")
    text.append("The ordered checkpoints belong to one trajectory. Intervals describe held-out document variability conditional on that trajectory.")
    totals=[sum(c[name]["certified_rows"] for c in cell.values()) for name in CENTERS]
    text.append("Across the 4,096 held-out positions and states the raw, softmax-weighted, maximum and arithmetic-mean centers certified KL at most 0.002 on "+
                ", ".join(f"{n:,}" for n in totals)+" rows, respectively. At step 143,000 their measured KL values were "+
                ", ".join(f"{cell['143000'][name]['kl'][0]:.6f}" for name in CENTERS)+" nat/token.")
    text.append("Using calibration rows alone, mean absolute errors for predicting held-out raw hard-target changes at the eight states were "+", ".join(f"{r['mae'][k]:.4f}" for k in PREDICTORS)+" nat/token for zero, clean-to-cast KL, the labeled calibration mean, the known-error Fisher approximation and the binade-spacing approximation, respectively.")
    decreases=[k for k,v in r["adjacent_raw_hard"].items() if v["bonferroni"][2]<0]
    if decreases:
        text.append("Paired adjacent differences with Bonferroni-adjusted intervals below zero occurred on entering step"+("s " if len(decreases)>1 else " ")+", ".join(f"{int(s):,}" for s in decreases)+".")
    failures=sum(1 for c in cell.values() for x in c.values() if x["max_kl_minus_U"]>1e-10)
    text.append(f"The certificate held in all {len(CENTERS)*len(STEPS)*512:,} row-center comparisons." if not failures else "The numerical certificate check recorded violations.")
    return "\n".join(text)+"\n"


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path)
    ap.add_argument("--paper",type=Path)
    a=ap.parse_args()
    report=summarize()
    if a.out: write_json(a.out,report)
    if a.paper: a.paper.write_text(paper(report),encoding="utf8")
    if not a.out: print(json.dumps(report,indent=2))

