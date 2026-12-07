"""Render the paper's market table directly from the two locked score panels."""
import csv
from pathlib import Path

LABELS={"static":"Static","importance":"Importance","rom":"Romarchive","unsloth":"Unsloth","artemis":"Artemis"}


def render(root,out):
    import json
    sizes=json.loads((Path(__file__).with_name("market_sources.json")).read_text())["models"]
    def means(path):
        data=list(csv.DictReader(path.read_text(encoding="utf8").splitlines()))
        from statistics import fmean
        return {n:fmean(float(r["dense"]) for r in data if r["candidate"]==n) for n in LABELS}
    source=means(root/"market/scores.csv")
    unseen=means(root/"market-corpus/scores.csv")
    rows=[r"\begin{table}[t]\centering\small",
          r"\caption{Five published Q4\_K\_M text files of Qwen3.5-0.8B. Mean full-vocabulary KL (nat/token) under each panel's own teacher. MB denotes $10^6$ bytes.}\label{tab:market}",
          r"\begin{tabular}{@{}lrrr@{}}\toprule",
          r"GGUF & MB & External, 168 & GUM, 24\\\midrule"]
    for n in sorted(source,key=lambda x:(source[x],x)):
        rows.append(f"{LABELS[n]} & {sizes[n][3]/1e6:.3f} & {source[n]:.6f} & {unseen[n]:.6f}"+r"\\")
    rows.extend([r"\bottomrule\end{tabular}",r"\end{table}"])
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_bytes(("\n".join(rows)+"\n").encode("utf8"))


if __name__=="__main__":
    root=Path(__file__).resolve().parents[1]
    render(root/"results",root/"paper/market-table.tex")
