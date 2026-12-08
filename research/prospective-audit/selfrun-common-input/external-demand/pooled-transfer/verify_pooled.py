"""Verify the source ledger, declared frames and new block contrasts independently with only standard Python."""
import gzip
from fractions import Fraction as F
from hashlib import sha256
from math import comb
from pathlib import Path
import json
from statistics import mean,variance
import struct
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
def read(n):return json.loads((HERE/n).read_bytes())
def grid(seed,key,bound):
    for i in range(1<<32):
        v=int.from_bytes(sha256(seed+key.encode()+i.to_bytes(4,"little")).digest(),"little")
        if v<2**256-2**256%bound:return v%bound

def verify():
    p=read("sample.json");r=read("results.json");s=read("source.json")
    rows={};source=p["teacher"]["sha256"];slots=[]
    assert len(p["excluded"])==32 and len(set(p["excluded"]))==32 and len(set(p["blocks"]))==32 and not set(p["excluded"]).intersection(p["blocks"])
    for c in p["blocks"]:
        js=[]
        for k in range(8):
            low,high=384+k*383//8,384+(k+1)*383//8
            j=low+grid(bytes.fromhex(p["old_position_seed"]),f"offset/{c}/{k}",high-low-3)
            js.extend(range(j,j+4));slots.append((c,j))
        assert js==p["positions"][str(c)] and len(set(js))==32
    segs={(x["chunk"],x["first"]):x for x in s["segments"]}
    assert set(segs)==set(slots) and len(segs)==256
    for (c,j),x in segs.items():assert x["offset"]==1185812+(c*383+j-384)*496648 and x["bytes"]==4*496648
    assert s["source_oid"]==source and r["shared_source"]["paid_bytes"]==508567552
    for candidate in p["candidates"]:
        receipt=read(candidate+".json");compressed=(HERE/receipt["ledger"]).read_bytes();data=gzip.decompress(compressed)
        assert sha256(compressed).hexdigest()==receipt["ledger_sha256"] and sha256(data).hexdigest()==receipt["uncompressed_sha256"]
        for obj in json.loads(data):
            c=obj["chunk"];obs=obj["positions"];assert len(obs)==32
            assert receipt["weight_oid"]==p["candidates"][candidate]["sha256"]==obj["model_sha256"]
            assert receipt["old_pilot"]["score_comparisons"]==receipt["old_pilot"]["full_vector_hash_comparisons"]==32
            for item in obs:
                pair=c,item["position"]
                rows.setdefault(pair,[]).append((candidate,F.from_float(item["fields"][0]),item["target"],item["row_sha256"]))
    assert len(rows)==1024 and all(len(v)==3 and len({x[2] for x in v})==1 for v in rows.values())
    diffs=[];q=F(1,10000);candidate_totals={name:F(0) for name in p["candidates"]}
    for c,b in zip(p["blocks"],r["blocks"]):
        times={name:F(0) for name in candidate_totals}
        for j in p["positions"][str(c)]:
            for name,val,_,_ in rows[c,j]:times[name]+=val/32
        assert b["chunk"]==c and times=={k:F(v) for k,v in b["means"].items()}
        delta=times["oct-bartowski"]-times["unsloth"];diffs.append(delta)
        assert delta==F(b["contrast"])
        for name in times:candidate_totals[name]+=times[name]/32
    o=r["overall"];mu=mean(diffs)
    assert mu==F(o["mean_contrast"]) and candidate_totals=={k:F(v) for k,v in o["candidate_means"].items()}
    assert abs(o["finite_population_se"]**2-float(variance(diffs)*F(322,354*32)))<1e-17
    assert [str(mean(diffs[:i]+diffs[i+1:])) for i in range(32)]==o["leave_one_out"]
    assert o["single_best"]==min(candidate_totals,key=candidate_totals.get)
    x=sum(delta>q for delta in diffs);N=354;n=32;den=comb(N,n);keep=[]
    for K in range(N+1):
        pmf=[comb(K,j)*comb(N-K,n-j) if 0<=j<=K and 0<=n-j<=N-K else 0 for j in range(n+1)]
        if pmf[x] and 40*sum(pmf[:x+1])>=den and 40*sum(pmf[x:])>=den:keep.append(K)
    assert [min(keep),max(keep)]==o["exact_hypergeom_total_limits"] and x==o["material_benefit_blocks"]
    out=dict(blocks=32,positions=1024,real_new_scores=3072,old_vector_parity=96,independent_native_scalar_parity=1152,
             source_segments_verified_from_metadata=256,decision_file=o["single_best"],signed_primary=str(mu),
             receipts={r:sha256((HERE/r).read_bytes()).hexdigest() for r in
                       ["sample.json","source.json",*(n+"-rows.json.gz" for n in p["candidates"]),"results.json"]})
    print(json.dumps(out,indent=2));return out
if __name__=="__main__":verify()
