"""Rebuild the cache study from the published per-packet and per-format records."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np

import advice_baselines
import advice_score
import encoder_score
import encoder_whole_score
import joint_panel
import partial_score
import phase_score
import storage_score

ROOT = Path(__file__).resolve().parents[1]
MODELS = joint_panel.MODELS
NAMES = ("DistilGPT2", "OPT-125m", "Pythia-1B")


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def records(path):
    with gzip.open(path, "rt", encoding="utf8", newline="") as reader:
        return list(csv.DictReader(reader))


def extended_joint(folder):
    result = {}
    for model in MODELS:
        optimized = records(folder / f"{model}-optimized.csv.gz")
        pivots = records(folder / f"{model}-pivot.csv.gz")
        expected = {(r["article"], r["position"]) for r in optimized}
        if len(expected) != 96 or len(optimized) != 96 or len(pivots) != 480:
            raise ValueError("Incorrect optimizer or stochastic panel")
        values = {k: np.array([float(r[k]) for r in optimized])
                  for k in ("upper", "lower", "weighted_lower", "weighted_upper")}
        if np.any(values["upper"] < values["lower"]-1e-10):
            raise ValueError("Invalid optimized risk bracket")
        model_result = dict(
            rows=len(expected),
            improvement_lower=1-float(values["upper"].mean()/values["weighted_lower"].mean()),
            improvement_upper=1-float(values["lower"].mean()/values["weighted_upper"].mean()),
            dependence={},
        )
        for grid in sorted({r["grid"] for r in pivots}):
            grid_rows = [r for r in pivots if r["grid"] == grid]
            if {(r["article"], r["position"]) for r in grid_rows} != expected:
                raise ValueError("Unpaired pivot calculations")
            vals = {k: np.array([float(r[k]) for r in grid_rows])
                    for k in ("integral_lower","integral_upper","upper","witness")}
            if (np.any(vals["integral_upper"] < vals["integral_lower"]-1e-10) or
                    np.any(vals["upper"] < vals["witness"]-1e-10)):
                raise ValueError("Invalid dependence enclosure")
            model_result["dependence"][grid] = {k: float(v.mean()) for k,v in vals.items()}
        result[model] = model_result
    return result


def read_table(folder):
    impossibility = read_json(folder/"two-block.json")["models"]
    table = []
    for model, label in zip(MODELS, NAMES):
        raw = [r for r in records(folder/f"{model}.csv.gz")
               if r["writer"] == "shared" and float(r["budget"]) == .01]
        rates = {}
        for method in ("phase","cell"):
            selected = [r for r in raw if r["method"] == method]
            if len(selected) != 384:
                raise ValueError("Incorrect readback sample")
            rates[method] = sum(r["at_two"] != "unresolved" for r in selected) / len(selected)
        w = impossibility[model]
        if sum(r["product_excluded_by_two"] and r["phase_decides_by_two"] for r in w["packets"]) != w["both"]:
            raise ValueError("Inconsistent witness count")
        lo, hi = w["both_document_percentile_95"]
        table.append(dict(model=label,phase=rates["phase"],cell=rates["cell"],
                          excluded_and_phase=w["both"]/w["draws"],lo=lo,hi=hi))
    return table


def check_block_phase(folder):
    issued=read_json(folder/"block-phase.json")["models"]
    out={}
    for model in MODELS:
        item=issued[model]
        rows=item["packets"]
        flags={}
        for r in rows:
            disallowed=r["block_excluded_by_two"]
            if disallowed and r["covered_pairs"]!=item["distinct_pairs"]:
                raise ValueError("A two-block lower certificate left an unsupported pair")
            flags.setdefault(r["article"],[]).append(disallowed and r["phase_decides_by_two"])
        rates=np.array([np.mean(row) for _,row in sorted(flags.items())])
        if len(rows)!=384 or len(rates)!=48 or any(len(row)!=8 for row in flags.values()):
            raise ValueError("Invalid two-block witness panel")
        both=sum(sum(d) for d in flags.values())
        excluded=sum(r["block_excluded_by_two"] for r in rows)
        if (excluded!=item["block_excluded"] or both!=item["both"] or
                excluded+item["has_a_certifying_pair"]!=len(rows)):
            raise ValueError("Unclassified packets")
        sel=np.random.default_rng(15113).integers(0,len(rates),(4000,len(rates)))
        ci=np.quantile(rates[sel].mean(axis=1),[.025,.975])
        if not np.allclose(ci,item["both_document_percentile_95"],rtol=0,atol=1e-13):
            raise ValueError("Two-block bootstrap mismatch")
        out[model]=dict(excluded=excluded,both=both,decisive_pair=item["has_a_certifying_pair"],ci=ci.tolist())
    return out


def plot(table, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.65), layout="constrained",
                             gridspec_kw={"width_ratios":[1, 1.16]})
    ax = axes[0]
    ax.set_title("A   One realized readback decision",loc="left",fontsize=10)
    exp = np.exp
    z = np.array([0.,7.5,7.125,7.25])
    p = exp(z-z.max()) * [1,1,31,31]
    p /= p.sum()
    states = ([0,0,-.125,-.25], [0,0,-.125,.25], [0,0,.375,.25])
    kl = [np.log(p @ exp(e)) - p @ e for e in states]
    xs = np.arange(3)
    ax.bar(xs,kl,color=["#26636c","#bc592b","#26636c"],width=.57)
    ax.axhline(.01,color="#444",ls="--",lw=1)
    ax.set(xticks=xs,xticklabels=["Both low","B high","Both high"],ylim=(0,.022),
           ylabel="Forward KL (nats per row)")
    ax.text(-.43,.0106,"0.01 budget",size=8)
    ax = axes[1]
    ax.set_title("B   Resolved within two reads",loc="left",fontsize=10)
    y = np.arange(3)
    for i, row in enumerate(table):
        ax.plot([row["cell"],row["phase"]],[i,i],color="#aeb9bd",lw=1.4)
    ax.scatter([v["phase"] for v in table],y,color="#26636c",marker="o",label="Known phase")
    ax.scatter([v["cell"] for v in table],y,color="#bc592b",marker="s",label="Arbitrary endpoints")
    ax.set(yticks=y,yticklabels=NAMES,xlim=(.28,1.025),ylim=(2.6,-.65))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower center",bbox_to_anchor=(.46,-.31),ncol=2,frameon=False,
              handletextpad=.15,columnspacing=.6,fontsize=7)
    for a in axes:
        a.spines[["right","top"]].set_visible(False)
        a.tick_params(labelsize=8)
    fig.savefig(folder/"cache-readback.png",dpi=280)
    plt.close(fig)


def run(out, same):
    archived = ROOT/"results"
    generated = out/"tables"/"cache"
    generated.mkdir(parents=True,exist_ok=True)
    for name, score in (("storage",storage_score.summarize),("partial",partial_score.summarize),
                        ("encoder",encoder_score.summarize),("encoder/whole",encoder_whole_score.summarize)):
        result=score()
        ref=archived/(name+"/summary.json" if "/" not in name else "encoder/whole-summary.json")
        same(result,read_json(ref),name)
        (generated/(name.replace("/","-")+".json")).write_text(json.dumps(result,indent=2)+"\n","utf8")
    advice=advice_score.evaluate(archived/"advice")
    same(advice,read_json(archived/"advice/summary.json"),"reference-only reader")
    (generated/"advice.json").write_text(json.dumps(advice,indent=2)+"\n","utf8")
    simple=read_json(archived/"advice"/"simple-summary.json")
    for model in MODELS:
        with (archived/"advice"/f"simple-{model}.csv").open(encoding="utf8",newline="") as f:
            raw=list(csv.DictReader(f))
        for row in raw:
            for field in ("position","rep","ambiguous","verdict","full_label","exact_label","exact_cost",
                          "index_bytes","read_bytes","reads","bytes"):
                row[field]=int(row[field])
        same(advice_baselines.aggregate(raw),simple["models"][model],f"same-budget baselines/{model}")
    target = archived/"joint"
    values = {m:joint_panel.summarize(target,m) for m in MODELS}
    same(values,read_json(target/"summary.json"),"joint panel")
    extended = extended_joint(target)
    same(extended,read_json(target/"extensions.json"),"joint extension")
    folder = archived/"phase-read"
    expected = read_json(folder/"summary.json")
    phase = phase_score.score(folder,expected["verification"])
    same(phase,expected,"phase")
    two_blocks=check_block_phase(folder)
    (generated/"block-phase.json").write_text(json.dumps(two_blocks,indent=2)+"\n","utf8")
    with (archived/"encoder/midpoint-wiki.csv").open(encoding="utf8") as f:
        mid=list(csv.DictReader(f))
    for model in MODELS:
        rows=[r for r in mid if r["model"]==model]
        if len(rows)!=96 or any(float(r["gap_nat"])>float(r["overlap_nat"])+1e-10 for r in rows):
            raise ValueError("Incomplete or violated midpoint bound")
    table = read_table(folder)
    latex=(ROOT/"paper/strong-tables.tex").read_text("utf8")
    for row in table:
        cells=(f'{row["model"]} & {100*row["phase"]:.1f}\\% & {100*row["cell"]:.1f}\\% & '
               f'{100*row["excluded_and_phase"]:.1f}\\% [{100*row["lo"]:.1f},{100*row["hi"]:.1f}]')
        if cells not in latex:
            raise ValueError(f"PDF input differs from primary records: {cells}")
    figure_dir = out/"figures"
    figure_dir.mkdir(parents=True,exist_ok=True)
    with (figure_dir/"cache-readback.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=table[0],lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    if (ROOT/"figures/cache-readback.csv").read_bytes() != (figure_dir/"cache-readback.csv").read_bytes():
        raise ValueError("Readback figure data mismatch")
    plot(table,figure_dir)
    print("Verified storage, partial readback, dependence, target shift, stochastic readback and AG News tables.")
