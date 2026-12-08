"""Independently sum byte ledgers and resample the 16 chunk pairs, standard library only."""
import hashlib
import json
from pathlib import Path
import random
from statistics import median

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_bytes())


def percentiles(values):
    s=sorted(values)
    def q(p):
        x=p*(len(s)-1)
        k=int(x)
        return s[k]+(s[min(k+1,len(s)-1)]-s[k])*(x-k)
    return [q(.025),q(.975)]


def table_bytes():
    r=read("ranges.json")
    e=read("encoded.json")
    service=read("service-records.json")
    boot=random.Random(20261208)
    def pick(key,ids,k):
        return sorted(ids,key=lambda x:(hashlib.sha256(f"eaddario-public-cache-v1/{key}/{x}".encode()).hexdigest(),x))[:k]
    assert pick("chunk",range(r["total_chunks"]),16)==r["chunks"]
    for c in r["chunks"]:
        assert sorted(pick(f"row/{c}",range(r["context"]//2,r["context"]-1),4))==r["sample"][str(c)]
    s={(x["chunk"],x["position"]):x for x in service["rows"]}
    rows={(x["chunk"],x["position"]):x for x in e["selected_rows"]}
    assert len(rows)==len(s)==443 and set(rows)==set(s)
    results=[]
    for g in e["groups"]:
        c=g["chunk"]
        pos=r["sample"][str(c)] if g["frame"]=="sample" else range(r["context"]//2,r["context"]-1)
        header=48+8*len(pos)
        assert header==g["header_bytes"] and len(pos)==g["rows"]
        entry={"frame":g["frame"],"chunk":c,"rows":len(pos)}
        for key,old in [("original","raw_bytes"),("lossless","lossless_bytes"),("canonical","effective_bytes")]:
            n=header+sum(rows[c,j][old] for j in pos)
            assert n==g[{"original":"raw_bytes","lossless":"native_bytes","canonical":"effective_bytes"}[key]]
            entry[key]=n
        entry["service"]=header+sum(s[c,j]["bytes"] for j in pos)
        results.append(entry)
    sample=[g for g in results if g["frame"]=="sample"]
    keys=["original","lossless","canonical","service"]
    totals={k:sum(g[k] for g in sample) for k in keys}
    ratios=[]
    for _ in range(10000):
        repl=boot.choices(sample,k=len(sample))
        ratios.append(1-sum(a["canonical"] for a in repl)/sum(a["lossless"] for a in repl))
    return dict(sample_chunks=len(sample),rows=len(sample)*4,sample_bytes=totals,
        canonical_saving_vs_lossless=1-totals["canonical"]/totals["lossless"],
        paired_chunk_interval=percentiles(ratios),
        median_chunk_saving_vs_raw=1-median(g["canonical"]/g["original"] for g in sample),
        improved_chunks=sum(g["canonical"]<g["lossless"] for g in sample),
        full=next(g for g in results if g["frame"]=="full"))


if __name__=="__main__":
    print(json.dumps(table_bytes(),indent=2))
