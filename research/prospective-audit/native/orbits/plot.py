"""Render the two difficult deployment pairs from the sealed outer bounds and row witnesses."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WIDTHS = (4, 6, 8, 12, 16)
PANELS = (("qwen-stress", "rom/static", "Qwen: Rom minus static"),
          ("smol-pair", "layer26/layer08", "SmolLM2: block 26 minus block 8"))


def data():
    for study, pair, _ in PANELS:
        report = json.loads((HERE / "evidence" / (study + ".json")).read_bytes())
        cfg = ROOT / study
        if study == "qwen-stress":
            result = json.loads((cfg / "results/results.json").read_bytes())
            truth = result["actual_pair_gaps_A_minus_B"][pair]
        else:
            truth = json.loads((cfg / "results.json").read_bytes())["signed_gap"]
        for width in WIDTHS:
            q = report["pair_stage_witnesses"][pair][str(width)]
            low, high = q["sealed_maximum_conditioned_outer"]
            yield (study, width, report["gamma"], low, high,
                   sum(q["min"]["interval"])/2, sum(q["max"]["interval"])/2, truth)


def main():
    rows = list(data())
    full = ROOT / "native/fullword"
    header = json.loads((full / "normalizer/evidence/ucrt-header-reader.json").read_bytes())
    lower, upper = header["mean_signed_pair_bounds"]["header_exp_6e-06_log_1e-07"]
    witness = json.loads((full / "mass-witness.json").read_bytes())
    attained = sum(witness["constructions"]["all_code_bins"]["interval"])/2
    twelve = json.loads((full / "normalizer/evidence/prefix12-witness.json").read_bytes())
    new_witness = {12: sum(twelve["witness_interval"])/2, 16: attained}
    twelve_reader = json.loads((full / "normalizer/evidence/prefix12-reader.json").read_bytes())
    both_headers = {12: twelve_reader["signed_gap_interval"], 16: (lower, upper)}
    with (HERE/"observations.csv").open("w", newline="", encoding="utf8") as table:
        writer = csv.writer(table, lineterminator="\n")
        writer.writerow(("panel","bits","gamma","outer_lower","outer_upper","attained_min","attained_max","observed_gap"))
        writer.writerows(rows)
    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.6}):
        fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.95), sharey=True, sharex=True)
        for ax, (study, _, title) in zip(axes, PANELS):
            ax.set_xscale("symlog", linthresh=1, base=10)
            ax.axvspan(-1, 1, color="#e1ebef", zorder=0)
            ax.axvline(0, color="#696969", linewidth=.65)
            for i, row in enumerate(r for r in rows if r[0] == study):
                _, width, gamma, lo, hi, wmin, wmax, truth = row
                ax.plot([lo/gamma,hi/gamma], [i,i], color="#333333", marker="|", markersize=6, lw=1)
                ax.plot([wmin/gamma,wmax/gamma], [i,i], linestyle="none", marker="o", ms=4.5,
                        color="#006591", mfc="white", mew=1.15)
                ax.plot(truth/gamma, i-.13, "v", ms=4, color="#ad4610")
                if study == "qwen-stress" and width in both_headers:
                    lower, upper = both_headers[width]
                    ax.plot([lower/gamma,upper/gamma], [i+.16,i+.16], color="#147347",
                            marker="|", ms=6, lw=1.7)
                    ax.plot(new_witness[width]/gamma, i+.16, "s", ms=3.5, color="#147347")
            ax.set_title(title, fontsize=9, loc="left")
            ax.set_xticks([-100,-10,-1,0,1,10,100])
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.tick_params(length=3)
            ax.spines[["top","right"]].set_visible(False)
        axes[0].set(yticks=range(5), yticklabels=[str(w) for w in WIDTHS], ylim=(4.5,-.5), ylabel="Bits read per code")
        fig.supxlabel("Signed mean forward-KL gap / tolerance", y=.15, fontsize=9)
        handles = [Line2D([],[],color="#333333",marker="|",lw=1,label="Code + scale"),
                   Line2D([],[],color="#006591",marker="o",mfc="white",linestyle="none",label="Permutations"),
                   Line2D([],[],color="#ad4610",marker="v",linestyle="none",label="Observed"),
                   Line2D([],[],color="#147347",marker="s",ms=3.5,lw=1,label="Both headers / witness")]
        fig.legend(handles=handles, ncol=4, loc="lower center", frameon=False, fontsize=8)
        fig.subplots_adjust(left=.085,right=.985,top=.85,bottom=.33,wspace=.15)
        fig.savefig(HERE/"observations.pdf", metadata={"Title":"Identical-cache alternatives on two near-tolerance decisions","CreationDate":None,"ModDate":None})
        plt.close(fig)


if __name__ == "__main__":
    main()
