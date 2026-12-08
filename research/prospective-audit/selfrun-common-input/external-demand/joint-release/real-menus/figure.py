"""Plot every passage's exact graph coloring optima at the two release contracts."""
from collections import Counter
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
studies = json.loads((HERE / "results.json").read_bytes())["cases"]
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8, "pdf.fonttype":42,
                     "axes.linewidth":0.6, "axes.spines.top":False,"axes.spines.right":False})


def make():
    fig, axes = plt.subplots(1,2,figsize=(5.4,2.65),sharex=True,sharey=True)
    for ax, (key,title) in zip(axes,[("any","Any comparator"),("named_unsloth","Unsloth fixed")]):
        blocks = studies[key]["blocks"]
        def values(block):
            return tuple(block["tasks"][label]["messages"] for label in ("kl","joint"))
        counts = Counter(values(b) for k,b in blocks.items() if k != "147")
        assert sum(counts.values())==16
        ax.plot([1,7],[1,7],color=".56",lw=.75,ls=":",zorder=0)
        for (x,y), count in counts.items():
            # Every cell carries its integer count. Color is redundant with the number.
            ax.add_patch(Rectangle((x-.40,y-.40),.80,.80,facecolor=plt.cm.Blues(.22+count*.095),
                                   edgecolor="none",zorder=1))
            ax.text(x,y,str(count),ha="center",va="center",color="white" if count>=5 else "#162b39",
                    fontsize=9,fontweight="bold",zorder=2)
        x,y = values(blocks["147"])
        ax.add_patch(Rectangle((x-.46,y-.46),.92,.92,fill=False,edgecolor="#1c2830",lw=1.1,ls="--",zorder=3))
        ax.set(aspect="equal",xlim=(.46,7.53),ylim=(.46,7.53),xticks=range(1,8),yticks=range(1,8),
               xlabel="Messages for KL")
        ax.tick_params(length=2.5,pad=2)
        ax.set_title(title,fontsize=9,fontweight="bold",loc="left")
    axes[0].set_ylabel("Messages for both criteria")
    fig.subplots_adjust(left=.10,right=.995,wspace=.25,bottom=.18,top=.88)
    fig.savefig(HERE/"message-costs.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__":
    make()
