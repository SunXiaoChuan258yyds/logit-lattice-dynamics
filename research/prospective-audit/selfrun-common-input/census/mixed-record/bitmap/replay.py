"""Compare frozen menu thresholds at the same physical byte cap, with the standard library."""
from collections import defaultdict
from pathlib import Path
import json
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from tolerance import threshold

SEAL="2e0dbea4d4cf067a512b168d37f8ce27e93e11e6"
GAMMA=0.0001
def read(path):
    return json.loads(path.read_bytes())


def collect(panel,family):
    current=read(HERE/(panel+"-"+family+".json"))
    original_sparse=read(HERE.parents[1]/"qeval-certificate"/"upper-bounds"/(panel+"-"+family+".json"))
    original_mixed=read(HERE.parent/"records"/(panel+"-"+family+".json"))
    assert current["seal"]==SEAL and original_mixed["rows_sha256"]==current["rows_sha256"]
    assert current["candidates"]==original_mixed["candidates"]
    receipts=current["packets"]
    widths={kind:{r[kind]["k"] for r in receipts.values()} for kind in ("pure","mixed")}
    assert all(len(ks)==1 for ks in widths.values())
    assert all(val>=0 for modes in current["min_dense_enclosure_slack"].values() for val in modes.values())
    out=defaultdict(list)
    for scope,t in current["thresholds"].items():
        old_mix=original_mixed["panel" if scope=="all" else "documents"]
        if scope!="all":
            old_mix=old_mix[scope]
        for label,menu in current["menus"].items():
            for mode in ("offset","avx2"):
                pure,mixed=[threshold(menu,current["bounds"][scope][k][mode]) for k in ("pure","mixed")]
                assert (pure,mixed)==(t[label]["pure"][mode],t[label]["mixed"][mode])
                prev_s=threshold(menu,original_sparse["bounds"][scope]["8"][mode])
                prev_m=threshold(menu,old_mix["bounds"][mode])
                out["all" if scope=="all" else "documents",mode].append((prev_s,prev_m,pure,mixed))
    return out

def line(label,rows):
    totals=[sum(row[i]<=GAMMA for row in rows) for i in range(4)]
    gains=sum(x[3]<=GAMMA<x[2] for x in rows)
    losses=sum(x[2]<=GAMMA<x[3] for x in rows)
    smaller=sum(x[3]<x[2] for x in rows)
    larger=sum(x[3]>x[2] for x in rows)
    assert totals[3]-totals[2]==gains-losses
    print("| "+" | ".join(map(str,[label,len(rows),*totals,gains,losses,smaller,len(rows)-smaller-larger,larger]))+" |")

if __name__=="__main__":
    print("| Scope and contract | Menus | Original sparse | Original mixed | Bitmap sparse | Bitmap mixed | Mixed gains | Mixed losses | Smaller mixed threshold | Equal | Larger |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    natural=defaultdict(list)
    for p in ("census","panel1","panel2"):
        for f in ("smol135","qwen05"):
            for (scope,m),rows in collect(p,f).items():
                if p=="census":
                    line(f+" / "+m,rows)
                else:
                    natural[scope,m].extend(rows)
    for (scope,m),rows in natural.items():
        line("natural "+scope+" / "+m,rows)
