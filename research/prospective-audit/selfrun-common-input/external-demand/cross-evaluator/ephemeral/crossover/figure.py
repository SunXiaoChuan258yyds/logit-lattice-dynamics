"""Plot paired first-purchase times from the registered crossover."""
import hashlib
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent


def main():
    data = json.loads((HERE / "summary.json").read_text(encoding="utf8"))
    raw = (HERE / "measured.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == data["measured_sha256"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(6.55, 2.40), sharey=True)
    colors = ("#323943", "#007566")
    frames = list(data["primary"])
    assert frames[0] == "distributed" and len(frames) == 2
    for ax, mode, title in zip(axes, ("shared", "separate"),
                               ("One shared request for six files", "Six separate requests")):
        ax.axhline(0, color="#505050", linestyle="--", linewidth=.8)
        for x, frame in enumerate(frames):
            cell = data["primary"][frame][mode]
            old, new = ([1000*v for v in cell[key]["block_s"]] for key in ("legacy", "new"))
            assert len(old) == len(new) == 16
            for a, b in zip(old, new):
                ax.plot([x-.12, x+.12], [a, b], color="#aab3b6", linewidth=.61, zorder=1)
            for dx, values, color, marker in zip((-.12, .12), (old, new), colors, ("o", "s")):
                ax.scatter([x+dx]*16, values, s=5, c=color, marker=marker, alpha=.68, zorder=2)
                ax.plot([x+dx-.055, x+dx+.055], [statistics.median(values)]*2,
                        color=color, linewidth=2.2, zorder=3)
        ax.set_title(title, fontsize=9)
        ax.set_xticks((0, 1), ("16 chunks", "1 chunk"))
        ax.set_xlim(-.37, 1.37)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color="#e7e8e8", linewidth=.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Direct time − first purchase (ms)")
    handles = [Line2D([], [], color=colors[0], marker="o", linestyle="None", markersize=4,
                      label="Per-row implementation"),
               Line2D([], [], color=colors[1], marker="s", linestyle="None", markersize=4,
                      label="Coalesced implementation")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=.12, right=.99, top=.87, bottom=.26, wspace=.17)
    fig.savefig(HERE / "time-crossover.pdf", metadata={"Creator": "Matplotlib",
                "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
