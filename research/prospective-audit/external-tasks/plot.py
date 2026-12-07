"""Draw every registered release decision from the sealed and dense per-window measurements."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent


def main():
    sealed = json.loads((HERE / "predictions.json").read_bytes())["tasks"]
    scored = json.loads((HERE / "results.json").read_bytes())["tasks"]
    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 4, figsize=(6.75, 2.1), sharey=True)
        for ax, (key, source) in zip(axes, sealed.items(), strict=True):
            fam, preset = key.split("/")
            family_label = {"danube": "Danube", "olmo": "OLMo"}[fam]
            ax.set_title(f"{family_label} {preset[-1]}", fontsize=9)
            ax.axhline(0, color="#333333", linewidth=.65)
            ax.spines[["top", "right"]].set_visible(False)
            for i in range(1, 9):
                frame = f"window-{i:02d}"
                p = source["scopes"][frame]
                t = scored[key]["scopes"][frame]["truth"]
                assert p["n"] == 12
                a, b = p["names"]
                assert "-i1-" in a and "-static-" in b
                cheap = 1000*(p["qeval"]["means"][a] - p["qeval"]["means"][b])
                full = 1000*(t["means"][a] - t["means"][b])
                ax.plot([i, i], [cheap, full], color="#777777", lw=1)
                ax.plot(i, cheap, "^", mfc="white", mec="#96501f", ms=4)
                ax.plot(i, full, "o", color="#004b71", ms=3)
            ax.set(xticks=range(1, 9), xlim=(.5, 8.5))
            ax.tick_params(axis="both", length=2.5, labelsize=7)
        axes[0].set_ylabel("i1 minus static KL\n(millinats / position)")
        fig.supxlabel("Registered 12-document window", fontsize=8, y=.20)
        handles = [Line2D([], [], ls="none", marker="^", mfc="white", mec="#96501f", label="qeval top-128"),
                   Line2D([], [], ls="none", marker="o", ms=4, color="#004b71", label="Full teacher")]
        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
        fig.subplots_adjust(left=.115, right=.99, bottom=.39, top=.87, wspace=.17)
        fig.savefig(HERE / "windows.pdf", metadata={"Title": "All 32 registered LAMBADA window decisions", "CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
