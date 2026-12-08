"""Public-record holdout compression and precommitted break-even estimates."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE=Path(__file__).resolve().parent
h=HERE/"native-holdout"
pilot=json.loads((h/"forecast.json").read_bytes())
held=json.loads((h/"holdout.json").read_bytes())["panels"]
rows=[(a["predicted"],b["stats"]) for a,b in zip(pilot,held) if a["object_sha"]==b["object_sha"]]
assert len(rows)==6
labels=["Qwen3.5-9B","Granite 4.1-8B","Gemma 4-26B","K2-Horizon-MoVA","ttindall Qwen4","devvexus Qwen3.8"]
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,"axes.spines.top":False,
    "axes.spines.right":False,"axes.labelsize":8,"xtick.labelsize":7})
fig,(ax,bx)=plt.subplots(1,2,figsize=(6.70,2.52),gridspec_kw={"width_ratios":[1,1.3]})
y=np.arange(6)
for i,(a,b) in enumerate(rows):
    saving=100*(1-b["effective"]/b["full"])
    ax.barh(i,saving,height=.33,color="#27716b")
    ax.text(saving+1.2,i,f"{saving:.0f}%",va="center",fontsize=7.3)
    bx.plot([a["positive_from"],b["positive_from"]],[i,i],color="#808b92",lw=1.2,zorder=1)
    bx.scatter(a["positive_from"],i,facecolors="white",edgecolors="#45494c",marker="s",s=25,zorder=2)
    bx.scatter(b["positive_from"],i,color="#14625d",marker="o",s=27,zorder=3)
for a in [ax,bx]:
    a.set_ylim(5.55,-.6)
    a.axhline(3.5,color="#bfc3c6",lw=.65,ls="--")
    a.grid(axis="x",color="#e0e2e4",lw=.45)
    a.set_axisbelow(True)
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y",length=0)
ax.set_yticks(y,labels)
ax.set_xlim(0,64)
ax.set_xticks([0,20,40,60])
ax.set_xlabel("Fewer bytes per held-out read (%)")
bx.set_yticks(y,[])
bx.set_xscale("log")
bx.set_xlim(14,430)
bx.set_xticks([20,40,80,160,320],["20","40","80","160","320"])
bx.minorticks_off()
bx.set_xlabel("Reads to recover conversion cost")
bx.legend(handles=[Line2D([0],[0],marker="s",mfc="white",mec="#45494c",lw=0,label="Pilot prediction"),
                    Line2D([0],[0],marker="o",mfc="#14625d",mec="#14625d",lw=0,label="Held out")],
          ncol=2,loc="lower right",bbox_to_anchor=(1.02,1.0),frameon=False,fontsize=7,handletextpad=.2,columnspacing=.75)
ax.set_title("Storage",loc="left",fontweight="bold",fontsize=8.5)
bx.set_title("Reuse",loc="left",fontweight="bold",fontsize=8.5)
fig.subplots_adjust(left=.22,right=.98,bottom=.20,top=.85,wspace=.20)
fig.savefig(HERE/"public-holdout.pdf",metadata={"Title":"Public native archive holdout forecasts",
           "Author":"Anonymous","CreationDate":None,"ModDate":None})
plt.close(fig)
