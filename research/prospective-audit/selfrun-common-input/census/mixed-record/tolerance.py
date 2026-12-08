"""Recompute the whole certified-regret distribution at the matched high byte budget."""
import argparse
import bisect
from itertools import groupby
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAMILIES = ("smol135", "qwen05")
MODES = ("native", "sparse_offset", "mixed_offset", "sparse_avx2", "mixed_avx2")
def read(path):
    return json.loads(path.read_bytes())

def threshold(names, bounds):
    def upper(a, b):
        if a == b:
            return 0.
        if a < b:
            return bounds[a + "/" + b][1]
        return -bounds[b + "/" + a][0]
    return min(max(upper(a,b) for b in names) for a in names)

def scores(family):
    native = read(HERE.parent/"records"/(family+"-forecast.json"))
    sparse = read(HERE.parent/"qeval-certificate"/"upper-bounds"/("census-"+family+".json"))
    mixed = read(HERE/"records"/("census-"+family+".json"))
    bank = {"native": native["tiers"]["8"]["paired"]}
    for m in ("avx2","offset"):
        bank["sparse_"+m] = sparse["bounds"]["all"]["8"][m]
        bank["mixed_"+m] = mixed["panel"]["bounds"][m]
    rows = {menu: {m:threshold(spec["names"], bounds) for m,bounds in bank.items()}
            for menu,spec in native["menus"].items()}
    assert set(rows)==set(mixed["decisions"])
    expected = {"smol135":(277,209,328,306,330),"qwen05":(96,121,109,125,121)}
    assert tuple(sum(r[m]<=1e-4 for r in rows.values()) for m in MODES)==expected[family]
    return rows

def difference(rows, left, right):
    points = sorted({0.} | {r[m] for r in rows for m in (left,right)})
    l = sorted(r[left] for r in rows)
    r = sorted(row[right] for row in rows)
    return [(t, bisect.bisect_right(l,t)-bisect.bisect_right(r,t)) for t in points]

def summary(initial):
    result={}
    for family, by_menu in initial.items():
        rows=list(by_menu.values());result[family]={}
        for m in ("offset","avx2"):
            pts=difference(rows,"mixed_"+m,"sparse_"+m)
            extremes=[min(pts,key=lambda item:item[1]),max(pts,key=lambda item:item[1])]
            deltas=[r["mixed_"+m]-r["sparse_"+m] for r in rows]
            winner=("mixed_" if family=="smol135" else "sparse_")+m
            vs_native=[r[winner]-r["native"] for r in rows]
            result[family][m]={"mixed_better_tie_worse":[sum(x<0 for x in deltas),sum(x==0 for x in deltas),sum(x>0 for x in deltas)],
                               "preferred_family_record_vs_native_better_tie_worse":[sum(x<0 for x in vs_native),sum(x==0 for x in vs_native),sum(x>0 for x in vs_native)],
                               "min_at_threshold_and_delta":extremes[0],
                               "max_at_threshold_and_delta":extremes[1],
                               "change_at_registered_tolerance":sum(row["mixed_"+m]<=1e-4 for row in rows)-sum(row["sparse_"+m]<=1e-4 for row in rows)}
    return result

def plot(initial, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator
    plt.rcParams.update({"font.size":8.5,"axes.spines.right":False,"axes.spines.top":False,
                         "pdf.fonttype":42,"font.family":"DejaVu Sans"})
    palette=[("sparse","#0072B2","--","Sparse, 64-bit IDs"),
             ("mixed","#AD5020","--","Mixed, 64-bit IDs"),
             ("bitmap_pure","#0072B2","-","Sparse, bitmap"),
             ("bitmap_mixed","#AD5020",":","Mixed, bitmap")]
    for family,rows in initial.items():
        encoded=read(HERE/"bitmap"/("census-"+family+".json"))["thresholds"]["all"]
        for key,row in rows.items():
            for kind in ("pure","mixed"):
                for contract in ("offset","avx2"):
                    row["bitmap_"+kind+"_"+contract]=encoded[key][kind][contract]
    fig,axes=plt.subplots(2,2,figsize=(6.65,3.8),sharex=True,sharey=True)
    max_x = max(v for family in initial.values() for row in family.values() for v in row.values())
    left=0.;right=10**math.ceil(math.log10(max_x))
    for col,(family,data) in enumerate(initial.items()):
        n=len(data)
        axes[0,col].set_title(("SmolLM2-135M" if col==0 else "Qwen2.5-0.5B")+f"   ({n} menus)",fontsize=9.5)
        for ax,m in zip(axes[:,col],("offset","avx2")):
            for name,color,style,description in palette:
                key=name+"_"+m
                vals=sorted(row[key] for row in data.values())
                steps=[(v,len(list(g))) for v,g in groupby(vals)]
                cumulative=sum(hits for x,hits in steps if x==0.)
                xs=[left];ys=[n-cumulative]
                for x,hits in steps:
                    if x==0.:
                        continue
                    cumulative+=hits;xs.append(x);ys.append(n-cumulative)
                xs.append(right);ys.append(ys[-1])
                ax.step(xs,ys,where="post",label=description,
                        color=color,linestyle=style,linewidth=1.4)
            ax.axvline(1e-4,color="#222222",linewidth=.65,alpha=.7,zorder=0)
            ax.set_xscale("symlog",linthresh=1e-4,linscale=.8)
            ax.set_xlim(left,right)
            ax.set_yscale("symlog",linthresh=1,linscale=.7)
            ax.set_ylim(-.18,180)
            counts=[0,1,5,20,100]
            ax.set_yticks(counts,[str(x) for x in counts])
            ax.grid(axis="y",linewidth=.35,color=".83")
            ticks=[x for x in (0.,1e-4,1e-3,1e-2,1e-1,1.) if x<=right];ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.set_xticks(ticks,["0" if x==0 else f"$10^{{{round(math.log10(x))}}}$" for x in ticks])
    axes[0,0].set_ylabel("Offset only\nUncertified menus");axes[1,0].set_ylabel("AVX2 contract\nUncertified menus")
    fig.supxlabel("Allowed excess forward KL (nat / position)",fontsize=9,y=.09)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.51,-.01),ncol=4,frameon=False)
    fig.subplots_adjust(left=.13,right=.961,top=.91,bottom=.25,wspace=.16,hspace=.19)
    fig.savefig(output,metadata={"Title":"Fixed-budget certificate coverage over all regret tolerances",
                                "Author":"","CreationDate":None,"ModDate":None})
    plt.close(fig)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--pdf",type=Path);args=p.parse_args()
    data={f:scores(f) for f in FAMILIES}
    print(json.dumps(summary(data),indent=2))
    if args.pdf:plot(data,args.pdf)
