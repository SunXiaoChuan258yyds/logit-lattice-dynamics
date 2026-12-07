"""Draw the registered byte/ordering frontier from measured reader receipts."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent


def main():
    corpus = {"gum-dev": ("GUM", "#0072B2", "o"), "simplewiki": ("Wiki", "#A04700", "s")}
    with plt.rc_context({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.linewidth": .65}):
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.65, 2.5))
        rows = []
        for ax, (cfg, name) in zip(axes, [("pythia-160m-50304","Pythia-160M"),("granite-4.0-350m-100352","Granite-350M")]):
            for source, (_, color, marker) in corpus.items():
                for mode, style in [("prefix","-"), ("matched-rows","--")]:
                    xs, ys = [], []
                    for bits in [4, 6, 8, 12, 16]:
                        rec = json.loads((ROOT/"native"/"predictions"/cfg/(f"{mode}-{bits}.json")).read_bytes())["cells"][source]
                        decided, total = rec["strict_decided_pairs"], len(rec["pair_intervals"])
                        xs.append(100*rec["bytes_read"]/rec["native_full_bytes"])
                        ys.append(100*decided/total)
                        rows.append([cfg, source, mode, bits, rec["bytes_read"],rec["native_full_bytes"], decided,total])
                    ax.plot(xs,ys,linestyle=style, marker=marker,color=color,
                            markersize=6.8 if source=="gum-dev" else 3.3,
                            markerfacecolor="none" if source=="gum-dev" or mode!="prefix" else color, linewidth=1.15,
                            alpha=1 if mode=="prefix" else .8)
            ax.set_title(name)
            ax.set_xlim(21,103)
            ax.set_ylim(-4,105)
            ax.set_xticks([25,50,75,100])
            ax.set_yticks([0,25,50,75,100])
            ax.grid(axis="y",alpha=.22)
            ax.set_xlabel("Native 16-bit teacher bytes read (%)")
        axes[0].set_ylabel("Strictly ordered candidate pairs (%)")
        handles = [Line2D([],[],color=c,marker=m,linestyle="",label=label) for label,c,m in corpus.values()]
        handles += [Line2D([],[],color="black",ls="-",label="All rows, high bits"),
                    Line2D([],[],color="black",ls="--",label="Fewer complete rows")]
        fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.53,1.0),frameon=False,ncol=4,
                   handlelength=1.6,columnspacing=1.25)
        fig.subplots_adjust(left=.105,right=.99,bottom=.20,top=.75,wspace=.18)
        fig.savefig(ROOT/"frontier.pdf",metadata={"Title":"Strict model-pair certification at measured teacher byte budgets",
                    "CreationDate":None,"ModDate":None})
        plt.close(fig)
    with (ROOT/"frontier.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["family_axis","corpus","mode","bits_budget","actual_bytes","native_bytes","strict_pairs","all_pairs"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
