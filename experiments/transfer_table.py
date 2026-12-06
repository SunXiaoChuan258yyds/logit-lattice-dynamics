"""Render the OPT budget table from the locked forecasts and held-out summary."""
import argparse
import json
from pathlib import Path

from transfer_score import OPS, ROOT

LABELS=("BF16 natural","BF16 centered","FP16 natural","FP16 centered",
        r"BF16 $+128$",r"BF16 $+512$",r"BF16 $-512$",r"BF16 $+1024$",r"FP16 $+512$")


def render(forecast,result,model="OPT-125m",table_id="opt-transfer"):
    lines=[r"\begin{table*}[t]\centering\small",
           r"\caption{"+model+r". The forecast uses 64 calibration documents. The guarded interval assumes 2\% contamination and includes calibration-document uncertainty. The last column gives the observed hard-target excess and its paired 95\% document-bootstrap interval on 128 other documents, in nats/target. The dividing line separates ordinary heads from imposed offsets.}\label{tab:"+table_id+"}",
           r"\begin{tabular}{lrrlr}\toprule",
           r"Output operation & Calibration KL & Guarded interval & Budget call & Held-out excess [95\% interval] \\\midrule"]
    for i,(op,label) in enumerate(zip(OPS,LABELS)):
        if i==4:
            lines.append(r"\midrule")
        f=forecast["operations"][op]
        observed=result["operations"][op]
        low,high=f["guarded"]
        hlow,hhigh=observed["hard_interval"]
        lines.append(f"{label} & {f['points']['kl']:.6f} & [{low:+.6f}, {high:+.6f}] & {f['guarded_call']} & "
                     f"{observed['hard']:+.6f} [{hlow:+.6f}, {hhigh:+.6f}] "+r"\\")
    lines.append(r"\bottomrule\end{tabular}\end{table*}")
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path)
    ap.add_argument("--panel",choices=("transfer","transfer-1b"),default="transfer")
    args=ap.parse_args()
    f=json.loads((ROOT/"forecasts"/args.panel/"predictions.json").read_text(encoding="utf8"))
    s=json.loads((ROOT/"results"/args.panel/"summary.json").read_text(encoding="utf8"))
    output=args.out or ROOT/"reproduced"/(args.panel+"-table.tex")
    output.parent.mkdir(parents=True,exist_ok=True)
    title,table_id=("OPT-125m","opt-transfer") if args.panel=="transfer" else ("Pythia-1B","pythia-1b-transfer")
    output.write_text(render(f["predictions"],s,title,table_id),encoding="utf8")
