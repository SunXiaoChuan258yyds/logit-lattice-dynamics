"""Plot case-paired gap estimates and the cost of a guaranteed recommendation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def plot(root,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    decision=json.loads((root/"decision.json").read_bytes())
    stable=decision["winners"]["dense"]["candidate"]
    records=list(csv.DictReader((root/"pair-summary.csv").read_text("utf8").splitlines()))
    names=sorted((n for n in decision["candidates"] if n!=stable),
                 key=lambda n:decision["subgroups"]["panel"]["mean_scores"][n]["dense"])
    labels={"static":"Static","rom":"Romarchive","importance":"Importance","unsloth":"Unsloth","artemis":"Artemis"}
    plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    fig,(ax,ay)=plt.subplots(1,2,figsize=(7.05,2.65),layout="constrained")
    styles=[("dense","Full teacher","#222222","o"),("uniform512","Uniform, K=512","#0072b2","s"),
            ("grouped512","Grouped, K=512","#d55e00","^")]
    for j,(m,label,color,marker) in enumerate(styles):
        y=np.arange(len(names))+(j-1)*.23
        vals=[]; lo=[]; hi=[]
        for n in names:
            row=next(r for r in records if r["reader"]==m and {r["a"],r["b"]}=={n,stable})
            a,b,g=[float(row[k])*1000 for k in ("low","high","gap")]
            if row["a"]!=n: a,b,g=-b,-a,-g
            vals.append(g); lo.append(a); hi.append(b)
        ax.hlines(y,lo,hi,color=color,linewidth=.85)
        ax.scatter(vals,y,label=label,color=color,marker=marker,s=15,zorder=3)
    ax.axvline(0,color=".58",linewidth=.7)
    ax.set(yticks=range(len(names)),yticklabels=[labels[n] for n in names],xlabel=f"KL gap vs. {labels[stable]} (millinats/token)")
    ax.invert_yaxis()
    ax.legend(frameon=False,handlelength=1,loc="lower right",fontsize=7)
    ax.set_title("A   Five public quantizations",loc="left",fontsize=9,fontweight="bold")
    study=decision["audit"]
    hist=study["outward"]["trajectory"]
    y=[max(0,1000*r["upper_regret"]) for r in hist]
    ay.plot([r["reads"] for r in hist],y,"o-",color="#0072b2",markersize=2.5,linewidth=1.3)
    ay.axhline(.1,color="#b84b00",ls="--",linewidth=1.0,label="0.1 millinat target")
    ay.set(xlabel="Cases with a full-teacher replay",ylabel="Certified excess loss (millinats/token)",
           xticks=[0,5,10,15,21],xlim=(-.5,21.5))
    ay.set_yscale("symlog",linthresh=.1,base=10,linscale=.75)
    ay.legend(loc="upper right",frameon=False,fontsize=7)
    ay.set_title("B   Best guarantee after each read",loc="left",fontsize=9,fontweight="bold")
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,metadata={"Title":"Five public quantizations and case replay","Creator":"market_figure.py","CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("results/market"))
    p.add_argument("--out",type=Path,default=Path("figures/market-cases.pdf"))
    a=p.parse_args()
    plot(a.root,a.out)
