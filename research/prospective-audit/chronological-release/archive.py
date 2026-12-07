"""Historically dated source replay. Dense teachers and candidate outputs have separate paths."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

HERE=Path(__file__).resolve().parent
AUDIT=HERE.parent
ROOT=AUDIT.parents[1]
WORK=ROOT.parent/"chronological-release"
OLD=ROOT.parent.parent/"q35-market"
sys.path[:0]=[str(AUDIT/"publisher-transfer"),str(AUDIT/"external-tasks")]
from study import DLL,QEV,WRITER,read,save,sha

FILES={"qwen":["ax","bug","oldcard","vultr","andy"],"gpt2":["al","bat","mr","mr-static","qf"]}


def download(proxy):
    import fetch
    catalog=read(HERE/"sources.json")["candidates"]
    cats=[]
    for fam,names in FILES.items():
        for n in names:
            item=catalog[fam][n]
            f=dict(id=fam+"-"+n,role="candidate",file=item["path"],bytes=item["bytes"],sha256=item["sha256"])
            cats.append(dict(repo=item["repo"],revision=item["first_commit"],files=[f]))
    fetch.HERE=WORK
    save(WORK/"inputs.json",dict(catalogs=cats))
    fetch.fetch(WORK,proxy,18)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--proxy")
    download(p.parse_args().proxy)
