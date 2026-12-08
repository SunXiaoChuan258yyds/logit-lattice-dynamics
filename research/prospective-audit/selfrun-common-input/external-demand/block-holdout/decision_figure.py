"""Render paired local decisions and all six actual matched service runs."""
from fractions import Fraction
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

HERE=Path(__file__).resolve().parent
trials=json.loads((HERE/"results.json").read_bytes())
systems=json.loads((HERE/"speed/summary.json").read_bytes())["systems"]
plt.rcParams.update({"font.size":8.0,"axes.labelsize":8.0,"axes.titlesize":8.5,"axes.spines.top":False,
                     "axes.spines.right":False,"pdf.fonttype":42,"axes.linewidth":.65,"font.family":"DejaVu Sans"})
fig,axes=plt.subplots(1,3,figsize=(7,2.3),gridspec_kw={"width_ratios":[1.65,1,1.08]})
a,b,c=axes
gains=[1000*float(Fraction(z["net"])) for z in trials["blocks"]]
a.axhline(0,color=".55",lw=.65)
a.vlines(range(1,17),0,gains,color="#336586",lw=1.1)
a.scatter(range(1,17),gains,color="#234861",s=13,zorder=3)
a.axhline(sum(gains)/len(gains),color=".28",ls="--",lw=.9)
a.text(16,3.25,"mean",ha="right",color=".2",fontsize=7)
a.set(xlim=(.4,16.6),ylim=(-1.25,24),xticks=[1,4,8,12,16],xlabel="Block in preregistered draw order",ylabel="Mean gain (millinat/position)")
a.set_title("Four menus in each block",loc="left",fontweight="bold")
labels=["Count","Literal","Active"]
colors=["#234861","#77919e","#bdcbca"]
charges=[systems[k]["serving_bytes"]["teacher_bytes"]/1e6 for k in "ABC"]
b.bar(range(3),charges,color=colors,width=.63,edgecolor=".25",linewidth=.5)
for i,v in enumerate(charges):b.text(i,v+3,f"{v:.1f}",ha="center",fontsize=7)
b.set(xticks=range(3),xticklabels=labels,ylim=(0,146),ylabel="Teacher input (decimal MB)")
b.set_title("Bytes per two sessions",loc="left",fontweight="bold")
for trial in range(6):
    c.plot(range(3),[systems[k]["wall"][trial] for k in "ABC"],color=".63",alpha=.8,lw=.6,marker="o",ms=2.6)
c.scatter(range(3),[systems[k]["median_wall"] for k in "ABC"],marker="_",s=105,lw=2,color="#234861",zorder=3)
c.set(xticks=range(3),xticklabels=labels,ylim=(2.40,3.84),ylabel="Wall time (seconds)")
c.set_title("Paired wall times",loc="left",fontweight="bold")
for axis in axes:
    axis.tick_params(length=2.5,width=.55,pad=2.3)
    axis.set_axisbelow(True)
    axis.grid(axis="y",color=".9",lw=.5)
fig.subplots_adjust(left=.079,right=.965,bottom=.24,top=.85,wspace=.58)
fig.savefig(HERE/"decision-cost.pdf",facecolor="white",metadata={"Title":"Local menu choices and measured service cost",
            "CreationDate":None,"ModDate":None,"Author":"Anonymous"})
