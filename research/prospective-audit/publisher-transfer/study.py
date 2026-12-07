"""Shared public file and decision menus for the publisher transfer study."""
from itertools import combinations
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXT = HERE.parent / "external-tasks"
sys.path.insert(0,str(EXT))
from common import read, save, sha, BASE, GAMMA, AUDIT
sys.path[:0]=[str(HERE),str(EXT)]

WORK = BASE / "publisher-transfer"
QEV = BASE / "prospective-corpus/qeval-source.py"
DLL = BASE / "native-cache/bin"
WRITER = BASE / "native-cache/upstream-perplexity.cpp"
INPUTS = HERE / "inputs.json"
PUBS = ["bartowski","mradermacher","quantfactory"]


def catalog():
    return {f["id"]:dict(f,family=r["family"],publisher=r["publisher"].lower())
            for r in read(INPUTS)["catalogs"] for f in r["files"] if f["role"]!="out-of-frame"}


def scopes():
    for corpus,offset in (("lambada",0),("wiki",48)):
        yield corpus,offset,offset+48
        for j in range(3):
            yield corpus+f"-{j+1}",offset+j*16,offset+(j+1)*16


def menus(names):
    yield "all",list(names)
    for a,b in combinations(names,2):
        yield a.split("-")[-1]+"_"+b.split("-")[-1],[a,b]

