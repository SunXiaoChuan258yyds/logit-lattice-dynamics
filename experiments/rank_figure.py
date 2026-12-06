"""Draw the local sign reversal and the thirty-layer frozen-data comparison."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(stats, output):
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.1, 3.12), layout="constrained")
    blue, red = "#226E85", "#AB4436"
    t = np.linspace(0, .3, 101)
    h = np.exp(-.5)
    w, s = (1-h)/2, .06
    logz = np.log(h + (w+s)*np.exp(-t) + (w-s)*np.exp(t))
    left.plot(t, logz+2*s*t, color=blue, label="Full teacher")
    left.plot(t, logz, color=red, ls="--", label="Uniform tail")
    left.axhline(0, color="#929292", lw=.65)
    left.set(xlabel="Candidate displacement t", ylabel="KL minus own self-score (nat)")
    left.set_title("A   Near the teacher", loc="left", fontsize=11, weight="bold")
    left.legend(frameon=False, fontsize=9)
    def ranks(values):
        return np.argsort(np.argsort(values, kind="stable"), kind="stable")+1
    x = ranks(stats["true_means"])
    for k, marker, color in [("512", "s", red), ("32768", "o", blue)]:
        y = ranks(stats[k]["cached_means"])
        right.scatter(x, y, facecolors="none", edgecolors=color, marker=marker,
                      s=28, lw=1.1, label=f"K = {int(k):,}", zorder=3)
    right.plot([1,30], [1,30], ls=":", color="#555555", lw=.9)
    right.annotate("Block 8", (x[8], 1), xytext=(18,5.8), fontsize=8,
                   arrowprops={"arrowstyle":"-", "lw":.7})
    right.set(xticks=[1,10,20,30], yticks=[1,10,20,30], xlim=(-.6,31.4), ylim=(-.6,31.4),
              xlabel="Rank with full teacher", ylabel="Rank with cached teacher")
    right.set_title("B   Equal-size block quantizations", loc="left", fontsize=11, weight="bold")
    right.legend(frameon=False, fontsize=8, loc="upper left")
    for ax in (left, right):
        ax.spines[["right","top"]].set_visible(False)
        ax.tick_params(labelsize=9)
    fig.savefig(output, dpi=260, facecolor="white", metadata={"Software":"rank_figure.py"})
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    draw(json.loads((root/"results/layer-selection/summary.json").read_text()),
         root/"figures/ranking-decisions.png")
