"""Pinned paths, input inventory and the primary and secondary decision frames."""
from pathlib import Path
import hashlib
import json
import sys

HERE=Path(__file__).resolve().parent
AUDIT=HERE.parent
ROOT=AUDIT.parents[1]
BASE=ROOT.parent
WORK=BASE/"external-tasks"
GAMMA=.0001
sys.path[:0]=[str(AUDIT/"native/fullword/normalizer"),str(AUDIT/"native/orbits"),str(AUDIT/"native/max_condition"),
              str(AUDIT/"native"),str(AUDIT/"assets"),str(AUDIT),str(ROOT/"experiments")]


def read(p):return json.loads(p.read_bytes())


def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_bytes((json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode())


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):h.update(b)
    return h.hexdigest()


def selected():
    src=read(HERE/"inputs.json")
    return {f["id"]:dict(f,family=r["family"],recipe=r["recipe"]) for r in src["catalogs"] for f in r["files"] if f["role"]!="out-of-frame"}


def frames():
    return [("primary",0,96)]+[(f"window-{j+1:02d}",12*j,12*j+12) for j in range(8)]


def pair(family,fmt):
    tag=fmt.lower().replace("_","-")
    return sorted(f"{family}-{s}-{tag}" for s in ("static","i1"))

