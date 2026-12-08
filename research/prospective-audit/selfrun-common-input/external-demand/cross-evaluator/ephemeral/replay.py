"""Recompute paired block timings and check the registered schedule without NumPy or models."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import struct
from statistics import median

HERE=Path(__file__).resolve().parent
MODES=("direct_view","direct_copy","transient","purchase","paid")
PATTERNS={"one_batch":1,"three_pairs":3,"six_singletons":6}
HORIZONS=("first","returning","two_batches")
COMPARISONS={"direct_minus_transient":("faster_direct","transient"),"purchase_minus_transient":("purchase","transient"),
             "direct_minus_paid":("faster_direct","paid"),"direct_minus_purchase":("faster_direct","purchase"),
             "transient_minus_paid":("transient","paid")}


def read(path):
    return json.loads(path.read_bytes())


def paired_gains(by_block,methods):
    a,b=methods
    differences=[x[a]-x[b] for x in by_block]
    return dict(positive_blocks=sum(x>0 for x in differences),blocks=len(differences),median_saved_s=median(differences),
                sum_saved_s=sum(differences),by_block_s=differences)


def reproduce():
    data=read(HERE/"measured.json")
    frame=read(HERE.parent/"ranges.json")
    assert data["protocol_commit"]=="2dba12c4277f38c0735b1ca3492ec22cd09a1334"
    assert sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest()==data["protocol_sha256"]
    assert sha256((HERE.parent/"serving.py").read_bytes()).hexdigest()==data["registered_writer_sha256"]
    rng=random.Random(data["seed"])
    excluded=set(frame["sample"]["147"])
    remaining=[p for p in range(384,767) if p not in excluded]
    eligible=[remaining[i:i+4] for i in range(0,len(remaining)-3,4)]
    blocks=sorted(eligible,key=lambda g:(sha256(f"ephemeral-native-qwen-v1/{g[0]}".encode()).digest(),g[0]))[:16]
    assert len(remaining)==379 and len(eligible)==94 and [data["blocks"][str(i)]["positions"] for i in range(16)]==blocks
    wire={r["position"]:r for r in read(HERE.parent/"service-records.json")["rows"] if r["chunk"]==147}
    native={r["position"]:r for r in read(HERE.parent/"encoded.json")["selected_rows"] if r["chunk"]==147}
    scores={}
    for n in data["candidate_order"]:
        scores[n]={r["position"]:r for r in read(HERE.parent/f"scores/{n}.json")["rows"] if r["chunk"]==147}
        cap=read(HERE.parent/f"forwards/{n}.json")
        row,=[r for r in cap["arrays"] if r["chunk"]==147]
        assert data["candidate_sources"][n]=={"qwen_weight_sha256":cap["weight"]["sha256"],"original_array_sha256_from_forward":row["sha256"]}
    for i,pp in enumerate(blocks):
        m=data["blocks"][str(i)]
        assert m["wire_sha256"]==[wire[p]["sha256"] for p in pp] and m["native_sha256"]==[native[p]["native_sha256"] for p in pp]
        assert m["service_container_bytes"]==16+sum(wire[p]["bytes"] for p in pp)
        gold=b"".join(struct.pack("<12d",*(scores[n][p][k] for k in data["fields"])) for n in data["candidate_order"] for p in pp)
        assert sha256(gold).hexdigest()==m["output_binary64_sha256"]
    expected=[]
    for rep in range(3):
        ids=list(range(16))
        rng.shuffle(ids)
        for i in ids:
            patterns=list(PATTERNS)
            rng.shuffle(patterns)
            for pattern in patterns:
                modes=list(MODES)
                rng.shuffle(modes)
                expected.extend((rep,i,pattern,m) for m in modes)
    runs=data["runs"]
    assert len(runs)==len(expected)==720
    by={}
    for order,(r,registered) in enumerate(zip(runs,expected)):
        rep,i,pat,mode=(r[k] for k in ("repeat","block","pattern","method"))
        assert (rep,i,pat,mode)==registered and r["order"]==order
        n=PATTERNS[pat]
        size=data["blocks"][str(i)]["service_container_bytes"]
        stride=frame["row_bytes"]
        for visit,b in enumerate(r["batches"]):
            raw=n if mode in ("direct_view","direct_copy","transient") else int(mode=="purchase" and visit==0)
            service=n if mode in ("paid","purchase") else 0
            assert b["raw_passes"]==raw and b["service_passes"]==service
            assert b["reference_read_bytes"]==raw*4*stride+service*size
            assert b["reference_write_bytes"]==(size if mode=="purchase" and visit==0 else 0)
            assert 0<=b["build_write_ns"]<=b["wall_ns"] and b["wall_ns"]>0 and b["cpu_ns"]>=0
        assert len(r["batches"])==2
        by[rep,i,pat,mode]=r["batches"]
    assert len(by)==720
    result={}
    for pat in PATTERNS:
        horizons={}
        for horizon in HORIZONS:
            rows=[]
            choices=[]
            for i in range(16):
                times={}
                for mode in MODES:
                    pairs=[by[rep,i,pat,mode] for rep in range(3)]
                    def elapsed(pair):
                        if horizon=="two_batches":return (pair[0]["wall_ns"]+pair[1]["wall_ns"])*1e-9
                        return pair[0 if horizon=="first" else 1]["wall_ns"]*1e-9
                    times[mode]=median(elapsed(pair) for pair in pairs)
                faster=min(("direct_view","direct_copy"),key=times.__getitem__)
                times["faster_direct"]=times[faster]
                choices.append(faster)
                rows.append(times)
            horizons[horizon]=dict(median_block_seconds={m:median(r[m] for r in rows) for m in (*MODES,"faster_direct")},
                faster_direct_by_block=choices,comparisons={n:paired_gains(rows,p) for n,p in COMPARISONS.items()})
        result[pat]=horizons
    return dict(protocol_commit=data["protocol_commit"],measured_sha256=sha256((HERE/"measured.json").read_bytes()).hexdigest(),
                positions=64,source_chunks=1,blocks=16,repeats=3,timed_arms=720,timed_batches=1440,
                candidate_row_scores=1440*6*4,fields_checked_per_score=12,
                host_busy_fraction=data["host_busy_fraction"],affinity_logical_cpu=data["affinity_logical_cpu"],
                summary=result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save",action="store_true")
    a=p.parse_args(); result=reproduce()
    if a.save:
        with (HERE/"summary.json").open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,indent=2)
            f.write("\n")
    else:
        assert result==read(HERE/"summary.json")
    print("720 randomized arms, 1440 batches and 34560 scored rows checked across 16 blocks from one chunk")
    for pattern,x in result["summary"].items():
        print(pattern,[(k,v["positive_blocks"],round(v["median_saved_s"],6)) for k,v in x["first"]["comparisons"].items()])
