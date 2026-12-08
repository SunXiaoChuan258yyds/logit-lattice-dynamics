"""All integer batch sizes on the original four projection panels. Exact input fractions."""
from fractions import Fraction
from itertools import product
import csv
import json
from math import comb
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from identify import gain
os.environ.setdefault("SOURCE_DATE_EPOCH","0")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def extremes(a,b,m,d,k):
    # No neither entries on this complete, known tally; c is fixed once a,b are assigned.
    states={(0,0):(0,0)}
    for j in range(d):
        nxt={}
        for (i,h),(lo,hi) in states.items():
            for u,v in product(range(a-i+1),range(b-h+1)):
                if u+v>m:
                    continue
                amount=comb(m-v,k)-comb(m-u,k)
                key=i+u,h+v
                low,high=nxt.get(key,(d*comb(m,k),-d*comb(m,k)))
                nxt[key]=min(low,lo+amount),max(high,hi+amount)
        states=nxt
    return states[a,b]


def build():
    data=json.loads((HERE/"endpoints.json").read_bytes())["frames"]["earlier-projection-panels"]
    a,b,t,w=data["counts"]
    m,d=data["m"],data["D"]
    assert w==0
    rows=[]
    for k in range(1,m+1):
        den=d*comb(m,k)
        lo,hi=extremes(a,b,m,d,k)
        actual=sum(gain(r,k) for r in data["documents"].values())
        assert lo<=actual<=hi
        rows.append([k,*(Fraction(x,den) for x in (lo,actual,hi))])
        if str(k) in data["results"]:
            old=data["results"][str(k)]
            assert [lo,actual,hi]==[old["lower"],old["actual"],old["upper"]]
    with (HERE/"curve.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["distinct_menus","sharp_lower","observed","sharp_upper"])
        writer.writerows(rows)
    x,lo,y,hi=map(list,zip(*rows))
    lo,y,hi=[list(map(float,v)) for v in (lo,y,hi)]
    with plt.rc_context({"font.size":7.6,"pdf.fonttype":42,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.linewidth":.65}):
        fig,ax=plt.subplots(figsize=(3.35,2.13),layout="constrained")
        ax.fill_between(x,lo,hi,color="#D5E2EB",label="Compatible with pooled tally")
        ax.plot(x,lo,linewidth=.8,color="#3D596C")
        ax.plot(x,hi,linewidth=.8,color="#3D596C")
        ax.axhline(0,color="#656565",linewidth=.65,linestyle="--")
        ax.plot(x,y,color="#852F1B",linewidth=1.8,label="Observed grouping")
        ax.set(xlim=(1,84),ylim=(-.8,.8),xticks=[1,21,42,63,84],
               yticks=[-.75,0,.75],xlabel="Distinct requests sharing one fallback",
               ylabel="Teacher calls saved\n(mixed versus pure)")
        ax.legend(loc="upper left",frameon=False,fontsize=6.8)
        fig.savefig(HERE/"fallback.pdf",metadata={"Title":"Sharp bounds on shared teacher reruns","Author":""})
        plt.close(fig)
    print("First batch admitting negative saving",next(k for k,lo,_,_ in rows if lo<0))
    print("Peak labelled saving",max(rows,key=lambda r:r[2])[:3])


if __name__=="__main__":
    build()
