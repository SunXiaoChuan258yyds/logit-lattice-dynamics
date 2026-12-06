"""Plot the actual across-position allocation and conditional gap uncertainty at fixed bytes."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PANELS=(
    ("lfm","LFM Vulkan","#858585",":"),
    ("lfm-cpu","LFM CPU","#355c83","-."),
    ("qwen","Qwen original (640)","#bf652f","--"),
    ("qwen-holdout","Qwen held out (160)","#176b61","-"),
)


def draw(out):
    fig,(a,b)=plt.subplots(1,2,figsize=(7.1,2.65),gridspec_kw={"width_ratios":[1,1.2]})
    source=[]
    for j,(mode,label,color,style) in enumerate(PANELS):
        folder=ROOT/"results"/("variable-rate-"+mode)
        data=json.loads((folder/"summary.json").read_bytes())
        with (folder/"rows.csv").open(newline="",encoding="utf8") as f:
            mass=np.array([float(x["mass"]) for x in csv.DictReader(f)])
        fraction=np.linspace(0,1,len(mass)+1)
        cumulative=np.r_[0.,np.cumsum(np.sort(mass)[::-1])/sum(mass)]
        a.plot(fraction,cumulative,color=color,ls=style,lw=1.6,label=label)
        fixed=data["methods"]["fixed"]["conditional_pair_rms"]*1e6
        variable=data["methods"]["variable"]["conditional_pair_rms"]*1e6
        b.plot([variable,fixed],[j,j],color=color,lw=2)
        b.scatter(fixed,j,marker="o",s=35,facecolor="white",edgecolor=color,zorder=3)
        b.scatter(variable,j,marker="s",s=31,color=color,zorder=3)
        for x,y in zip(fraction,cumulative):
            source.append(dict(panel=mode,position_fraction=float(x),mass_fraction=float(y),
                               fixed_sd_micro=fixed,variable_sd_micro=variable))
    a.plot([0,1],[0,1],color="#c4c4c4",lw=.7,zorder=0)
    a.set(xlim=(0,1),ylim=(0,1.02),xlabel="Positions, largest residual first",ylabel="Cumulative residual mass",
          xticks=[0,.25,.5,.75,1],yticks=[0,.25,.5,.75,1])
    b.set(xscale="log",xlabel="Conditional gap SD (micro-nats)",yticks=range(4),
          yticklabels=[x[1] for x in PANELS],xticks=[5,10,25,50,100,250])
    b.set_xticklabels(["5","10","25","50","100","250"])
    from matplotlib.lines import Line2D
    b.legend(handles=[Line2D([],[],color="black",marker="o",markerfacecolor="white",ls="",label="Fixed length"),
                      Line2D([],[],color="black",marker="s",ls="",label="Variable length")],
             loc="upper center",bbox_to_anchor=(.5,-.28),ncol=2,fontsize=7,frameon=False)
    a.legend(loc="lower right",fontsize=6.5,frameon=False)
    for ax in (a,b):
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=7)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
    a.set_title("Residual mass across positions",fontsize=9,weight="bold",loc="left")
    b.set_title("Precision at the same total bytes",fontsize=9,weight="bold",loc="left")
    fig.subplots_adjust(left=.083,right=.985,bottom=.27,top=.88,wspace=.60)
    out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/"position-allocation.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)
    with (out/"position-allocation.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(source[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(source)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"figures")
    draw(p.parse_args().out)
