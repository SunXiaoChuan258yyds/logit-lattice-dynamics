"""Verify and summarize the crossed measurements using only Python's standard library."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from statistics import median
import struct

HERE = Path(__file__).resolve().parent
CROSS = HERE.parents[1]
FRAMES = ("distributed", "within")
READERS = {"shared": "one_batch", "separate": "six_singletons"}
PATTERNS = {"one_batch": 1, "three_pairs": 3, "six_singletons": 6}
METHODS = ("direct_view", "direct_copy", "transient", "purchase", "paid")
MODES = ("raw", "service")
FIELDS = ("kld","kld_history","nll","nll_base","p_diff","same_top","nll2","nll_base2","nll_nll_base","kld2","p_diff2","p_diff4")
CANDIDATES = ("target","naive","target-B","bartowski","target-U","unsloth")


def load(path):
    return json.loads(path.read_bytes())


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def statistics(values):
    return dict(positive_blocks=sum(x > 0 for x in values), median_saved_s=median(values), block_s=values)


def schedule():
    rng = random.Random(28470148)
    for rep in range(3):
        panels = [(f, i) for f in FRAMES for i in range(16)]
        rng.shuffle(panels)
        for frame, index in panels:
            order = []
            implementations = ["legacy", "new"]
            rng.shuffle(implementations)
            for impl in implementations:
                if impl == "legacy":
                    modes = list(MODES)
                    rng.shuffle(modes)
                    for mode in modes:
                        readers = ["separate", "shared"]
                        rng.shuffle(readers)
                        order.extend([impl,mode,r] for r in readers)
                else:
                    patterns = list(PATTERNS)
                    rng.shuffle(patterns)
                    for pattern in patterns:
                        methods = list(METHODS)
                        rng.shuffle(methods)
                        order.extend([impl,pattern,m] for m in methods)
            yield dict(panel=f"{frame}/{index}", repeat=rep, order=order)


def verify_bindings(data, ranges):
    previous = load(HERE.parent/"measured.json")
    assert tuple(data["candidate_order"]) == CANDIDATES == tuple(previous["candidate_order"])
    files = {n:{r["chunk"]:r for r in load(CROSS/"forwards"/(n+".json"))["arrays"]} for n in CANDIDATES}
    values = {n:{(r["chunk"],r["position"]):r for r in load(CROSS/"scores"/(n+".json"))["rows"]} for n in CANDIDATES}
    wires = {(r["chunk"],r["position"]):r["bytes"] for r in load(CROSS/"service-records.json")["rows"]}
    blocks = data["panel_bindings"]
    assert len(blocks) == 32
    all_positions = set()
    for frame in FRAMES:
        for i in range(16):
            b = blocks[f"{frame}/{i}"]
            if frame == "distributed":
                chunk = ranges["chunks"][i]
                expected = ranges["sample"][str(chunk)]
            else:
                chunk = 147
                expected = previous["blocks"][str(i)]["positions"]
            assert b["chunk"] == chunk and b["positions"] == expected and len(expected) == 4
            for pos in expected:
                assert (chunk,pos) not in all_positions
                all_positions.add((chunk,pos))
            assert b["service_bytes"] == 16 + sum(wires[chunk,p] for p in expected)
            packed = b"".join(struct.pack("<12d", *(values[n][chunk,p][k] for k in FIELDS))
                              for n in CANDIDATES for p in expected)
            assert sha256(packed).hexdigest() == b["expected_scores_sha256"]
            for name in CANDIDATES:
                record = b["candidate_fingerprints"][name]
                assert record["array_sha256_from_frozen_forward"] == files[name][chunk]["sha256"]
                assert all(len(bytes.fromhex(h)) == 32 for h in record["rows"]) and len(record["rows"]) == 4
                if frame == "within":
                    assert record["rows"] == previous["blocks"][str(i)]["candidate_row_sha256"][name]
    assert len(all_positions) == 128 and len(set(c for c,p in all_positions)) == 16


def records(data, stride):
    legacy, newer = {}, {}
    announced = list(schedule())
    assert announced == data["schedule"]
    expected = {"new":[], "legacy":[]}
    for panel in announced:
        for impl, a, b in panel["order"]:
            expected[impl].append((panel["panel"],panel["repeat"],a,b))
    for r, key in zip(data["legacy"],expected["legacy"]):
        assert key == (r["panel"], r["repeat"], r["mode"], r["reuse"])
        assert set(r["client_wall_s"]) == set(CANDIDATES)
        assert all(math.isfinite(r[k]) and r[k]>=0 for k in ("reader_wall_s","reader_cpu_s","writer_wall_s","writer_cpu_s"))
        assert r["reader_wall_s"]>0 and (r["writer_wall_s"]==0) == (r["mode"]=="raw")
        legacy[key] = r
    for r, key in zip(data["new"],expected["new"]):
        assert key == (r["panel"],r["repeat"],r["pattern"],r["method"])
        assert len(r["batches"]) == 2
        n, mode = PATTERNS[r["pattern"]], r["method"]
        size = data["panel_bindings"][r["panel"]]["service_bytes"]
        for visit,t in enumerate(r["batches"]):
            k = n if mode in ("direct_view","direct_copy","transient") else int(mode=="purchase" and visit==0)
            m = n if mode in ("purchase","paid") else 0
            assert (k,m) == (t["raw_passes"],t["service_passes"])
            assert t["reference_read_bytes"] == k*4*stride + m*size
            assert t["reference_write_bytes"] == (size if mode=="purchase" and visit==0 else 0)
            assert 0 <= t["build_write_ns"] <= t["wall_ns"] and t["wall_ns"] > 0
        newer[key] = r["batches"]
    assert len(legacy)==len(data["legacy"])==len(expected["legacy"])==384
    assert len(newer)==len(data["new"])==len(expected["new"])==1440
    for panel in data["panel_bindings"]:
        for rep in range(3):
            for mode in MODES:
                a,b = (legacy[panel,rep,mode,k] for k in READERS)
                assert a["writer_wall_s"] == b["writer_wall_s"]
    return legacy,newer


def primary_results(legacy, newer):
    primary = {}
    for frame in FRAMES:
        primary[frame] = {}
        for reuse,pat in READERS.items():
            old,new = [],[]
            for i in range(16):
                panel=f"{frame}/{i}"
                old.append(median(legacy[panel,r,"raw",reuse]["reader_wall_s"] -
                                  legacy[panel,r,"service",reuse]["reader_wall_s"] -
                                  legacy[panel,r,"service",reuse]["writer_wall_s"] for r in range(3)))
                new.append(median((newer[panel,r,pat,"direct_view"][0]["wall_ns"] -
                                   newer[panel,r,pat,"purchase"][0]["wall_ns"])*1e-9 for r in range(3)))
            primary[frame][reuse] = dict(legacy=statistics(old),new=statistics(new),
                                         new_minus_legacy=statistics([y-x for x,y in zip(old,new)]))
    return primary


def secondary_results(newer):
    pairs = {"direct_minus_transient":("faster_direct","transient"),"direct_minus_purchase":("faster_direct","purchase"),
             "purchase_minus_transient":("purchase","transient"),"direct_minus_paid":("faster_direct","paid"),
             "transient_minus_paid":("transient","paid")}
    result={}
    for frame in FRAMES:
        result[frame]={}
        for pat in PATTERNS:
            result[frame][pat]={}
            for horizon,visits in (("first",(0,)),("returning",(1,)),("two_batches",(0,1))):
                blocks=[]
                for i in range(16):
                    panel=f"{frame}/{i}"
                    row={m:median(sum(newer[panel,r,pat,m][v]["wall_ns"] for v in visits)*1e-9 for r in range(3)) for m in METHODS}
                    row["faster_direct"]=min(row["direct_view"],row["direct_copy"])
                    blocks.append(row)
                result[frame][pat][horizon]=dict(median_block_seconds={k:median(b[k] for b in blocks) for k in blocks[0]},
                    comparisons={k:statistics([b[a]-b[c] for b in blocks]) for k,(a,c) in pairs.items()})
    return result


def reproduce():
    path=HERE/"measured.json"
    data=load(path)
    assert data["registration"]=="de0878046e5b6fc37e06a7a69c8fd1095743f9be" and data["seed"]==28470148
    assert data["implementations"]["legacy_sha256"]==fingerprint(CROSS/"benchmark.py")
    assert data["implementations"]["new_sha256"]==fingerprint(HERE.parent/"compare.py")
    assert 0<=data["host_busy_fraction"]<=1
    ranges=load(CROSS/"ranges.json")
    verify_bindings(data,ranges)
    legacy,newer=records(data,ranges["row_bytes"])
    primary=primary_results(legacy,newer)
    return dict(registration=data["registration"],measured_sha256=fingerprint(path),raw_legacy_arms=len(legacy),raw_new_arms=len(newer),
        repeats=3,blocks=32,positions=128,source_chunks=16,legacy_candidate_scores=len(legacy)*24,
        new_candidate_scores=len(newer)*48,fields_per_score=len(FIELDS),host_busy_fraction=data["host_busy_fraction"],
        primary=primary,secondary=secondary_results(newer),
        between_frame_difference_in_median_paired_implementation_effect_s={
            k:primary["within"][k]["new_minus_legacy"]["median_saved_s"]-primary["distributed"][k]["new_minus_legacy"]["median_saved_s"] for k in READERS})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save",action="store_true")
    a=p.parse_args()
    out=reproduce()
    if a.save:
        with (HERE/"summary.json").open("x",encoding="utf8",newline="\n") as f:
            json.dump(out,f,indent=2,allow_nan=False)
            f.write("\n")
    else:
        assert out==load(HERE/"summary.json")
    for frame,groups in out["primary"].items():
        for reuse,row in groups.items():
            print(frame, reuse, [(k,v["positive_blocks"],round(1000*v["median_saved_s"],3)) for k,v in row.items()])
    print("Candidate scores",out["legacy_candidate_scores"]+out["new_candidate_scores"],"host busy",round(out["host_busy_fraction"],4))
