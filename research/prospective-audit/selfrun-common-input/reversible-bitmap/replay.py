"""Reproduce tables from the local compact evidence, or collect a new heavyweight replay."""
import argparse
import gzip
import hashlib
import json
import math
import statistics
import zlib
from pathlib import Path

HERE=Path(__file__).resolve().parent
RAW=HERE.parents[4]/"reversible-bitmap-raw"
KEYS="lfm350 smol360 census-smol135 census-qwen05 gemma270 pythia smol panel1-smol135 panel1-qwen05 panel2-smol135 panel2-qwen05 qa-lfm350 qa-smol360".split()
METHODS=("norm","head","groups")


def read(path):
    return json.loads(path.read_bytes())


def collect(path):
    out={"protocol":"568345a", "zlib_runtime":zlib.ZLIB_RUNTIME_VERSION,"panels":{}}
    for key in KEYS:
        folder=RAW/key
        out["panels"][key]={name:read(folder/(name+".json")) for name in ("writer","reader","verification")}
    out["witness"]=read(RAW/"witness/physical-rewrite.json")
    out["timing"]=read(RAW/"benchmark.json")
    raw=json.dumps(out,sort_keys=True,separators=(",",":")).encode()
    path.write_bytes(gzip.compress(raw,compresslevel=9,mtime=0))


def report(out):
    p=out["panels"]
    counts={}
    def add_group(label,rec):
        values=[rec["menus"],rec["pure"],rec["mixed"],rec["strengthened_mixed"]]+[
            rec["results"][k]["certified"] for k in METHODS]
        assert None not in values,(label,values)
        counts[label]=[a+b for a,b in zip(counts.get(label,[0]*7),values)]
    for key,bundle in p.items():
        run=bundle["reader"]
        v=bundle["verification"]
        assert v["false_releases"]==0
        for doc,row in bundle["writer"]["documents"].items():
            assert all(x["written"]==row["pure_bytes"] for x in row["methods"].values())
        for scope,rec in run["scopes"].items():
            for k in METHODS:
                fixes=rec["results"][k]["abstention_replay"]
                assert set(fixes)==set(rec["baseline_unresolved"])
                assert rec["pure"]+sum(x[0] is not None for x in fixes.values())==rec["results"][k]["certified"]
            if key in ("lfm350","smol360"): label="projection"
            elif key.startswith("census"): label="census"
            elif key.startswith("panel"): label="natural-full" if scope=="all" else "natural-doc"
            elif key.startswith("qa"): label="qa-full" if scope=="all" else "qa-doc"
            elif key=="gemma270": label="gemma-triples-and-independent-matched-pair"
            else: label="publisher-pairs"
            add_group(label,rec)
    gm=counts.pop("gemma-triples-and-independent-matched-pair")
    assert gm == [72]*7
    counts["gemma-triples"]=[70]*7
    counts["gemma-matched-pairs"]=[2]*7
    print("scope,menus,pure,original-mixed,two-field-mixed,norm,head,groups")
    for k,v in sorted(counts.items()):
        print(k,*v,sep=",")
    print("Aggregate physical and correctness checks")
    for k in ("documents","source_rows","source_bytes","exact_row_roundtrips","checked_probability_coordinates",
              "tested_row_contrasts","certified_actions_checked","false_releases"):
        print(k,sum(bundle["verification"][k] for bundle in p.values()))
    for world,docs in out["witness"].items():
        print(world,"changed docs",{k:sum(x[k]["different"] for x in docs.values()) for k in METHODS})
    for key,obj in out["timing"].items():
        print("resident request",key,obj["menu"],"candidate partition seconds",round(obj["parts_s"],3))
        print({k:round(statistics.median(a["total_s"] for a in runs),3) for k,runs in obj["repeats"].items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--collect",type=Path,help="write a newly named archive using local raw outputs")
    args=parser.parse_args()
    path=HERE/"evidence.json.gz" if args.collect is None else args.collect
    if args.collect is not None:
        if path.exists():
            raise FileExistsError(path)
        collect(path)
    report(json.loads(gzip.decompress(path.read_bytes())))
    print("evidence SHA-256",hashlib.sha256(path.read_bytes()).hexdigest())
