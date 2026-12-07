"""Jointly rescore previously authenticated Qwen prefix witnesses on every file."""
import argparse
import gzip
import hashlib
import itertools
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent
NATIVE = AUDIT / "native"
sys.path[:0] = [str(NATIVE), str(AUDIT.parents[1] / "experiments")]
from market_score import certified_softmax
from native_intervals import encode_source_row
from panel_reader import prefix_rows
from verified_storage import pair_sum

GAMMA = 1e-4


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def paid_rows(base,width,bound,shape):
    n,v=shape
    folder=base/"qwen-stress/native"
    manifest=folder/"packet-manifest.json"
    assert sha(manifest)==bound["packet_manifest"]
    desc=read(manifest)
    cell=desc["cells"]["simplewiki"]
    path=folder/cell["native_file"]
    assert sha(path)==bound["native_packet"] and cell["prefix_sha256"]==bound["prefixes"]
    raw=np.memmap(path,dtype="u1",mode="r",offset=44,shape=(n,8+2*v))
    rows,length=prefix_rows(folder/cell["progressive_file"],cell,v,width,desc["meta_sha256"])
    assert length==cell["prefix_bytes"][str(width)] and list(rows)==list(range(n))
    for i,(header,codes) in rows.items():
        assert np.asarray(header,dtype="<f4").tobytes()==raw[i,:8].tobytes()
        assert np.array_equal(codes,raw[i,8:].view("<u2")>>(16-width))
    return raw


def regenerate(base, width):
    archive = read(NATIVE / "orbits/evidence/qwen-stress.json")
    bound = archive["inputs"]
    arr = {}
    for name, expected in {"teacher": bound["teacher_npy"], **bound["candidate_npy"]}.items():
        path = base / "qwen-stress/capture" / (name + ".npy")
        assert sha(path) == expected
        arr[name] = np.load(path, mmap_mode="r", allow_pickle=False)
    teachers = arr.pop("teacher")
    names = sorted(arr)
    rows, vocab = teachers.shape
    raw = paid_rows(base,width,bound,(rows,vocab))
    candidate_pairs = list(itertools.combinations(names,2))
    witnesses = ["original"] + [f"{a}/{b}/{direction}" for a,b in candidate_pairs for direction in ["min","max"]]
    hashes = {c: hashlib.sha256() for c in witnesses}
    means = {c: [] for c in witnesses}
    for i,z in enumerate(teachers):
        p, rel, _ = certified_softmax(z)
        assert float(z.max())-float(z.min()) < 511
        sorted_z_ids = np.argsort(z, kind="stable")
        words = raw[i,8:].view("<u2")
        high = words >> (16-width)
        logits = [np.asarray(arr[n][i], dtype=float) for n in names]
        parts = [certified_softmax(a)[2] for a in logits]
        # Report every loss relative to the SAME first file. Partition intervals
        # are separately certified. Rounding allowance covers binary subtraction,
        # products, balanced sum and addition (V < 2^24 and |logit| < 4096).
        assert max(np.abs(a).max() for a in logits) < 512
        contrasts = [logits[0]-a for a in logits]
        def score(key, px, alt):
            hashes[key].update(alt.tobytes())
            row = []
            for j,(d,part) in enumerate(zip(contrasts,parts)):
                if j == 0:
                    row.append([0.,0.])
                    continue
                u = pair_sum(px*d)
                allowance = 2*rel*(float(np.abs(d).max())+1) + 2**-37
                row.append([math.nextafter(u + (part[0]-parts[0][1])-allowance,-math.inf),
                            math.nextafter(u + (part[1]-parts[0][0])+allowance,math.inf)])
            means[key].append(row)
        score("original",p,z)
        for (a,b) in candidate_pairs:
            x,y = logits[names.index(a)],logits[names.index(b)]
            d = y-x
            bp = d-y
            rem = (y-(d-bp))+(-x-bp)
            for direction,sign in (("min",-1),("max",1)):
                keys = (sign*d,high) if not np.any(rem) else (sign*rem,sign*d,high)
                order = np.lexsort(keys)
                alt,px = np.empty_like(z), np.empty_like(p)
                alt[order],px[order] = z[sorted_z_ids],p[sorted_z_ids]
                key = f"{a}/{b}/{direction}"
                encoded = encode_source_row(alt)
                assert encoded[:8] == raw[i,:8].tobytes()
                assert np.array_equal(np.frombuffer(encoded,'<u2',offset=8,count=vocab) >> (16-width),high)
                score(key,px,alt)
    score_intervals = {}
    for key in witnesses:
        h = hashes[key].hexdigest()
        if key != "original":
            a,b,side = key.split("/")
            stage = archive["pair_stage_witnesses"][a+"/"+b][str(width)][side]
            assert h == stage["attained_teacher_rows_sha256"]
        x = np.array(means[key])
        vals = [[math.nextafter(math.fsum(x[:,j,0])/rows-2**-42,-math.inf),
                 math.nextafter(math.fsum(x[:,j,1])/rows+2**-42,math.inf)] for j in range(len(names))]
        score_intervals[key] = {"sha256": h, "relative_kl_intervals": vals}
    row_path = HERE / f"qwen-prefix-{width}-rows.json.gz"
    row_data = gzip.compress(json.dumps(means, separators=(",",":")).encode("ascii"),mtime=0)
    return ({"width":width,"names":names,"rows":rows,"prefix_sha256":bound["prefixes"][str(width)],
             "raw_input_sha256":bound["candidate_npy"],"teachers":score_intervals,
             "rows_gz_sha256":hashlib.sha256(row_data).hexdigest()},row_path,row_data)


def graph_edges(obj, randomized, outer=False):
    labels = list(obj["teachers"])
    intervals = {n: [[Fraction(lo), Fraction(hi)] for lo,hi in t["relative_kl_intervals"]]
                 for n,t in obj["teachers"].items()}
    gamma = Fraction(1,10000)
    adj = [set() for _ in labels]
    for i,j in itertools.combinations(range(len(labels)),2):
        u,v = (intervals[labels[z]] for z in (i,j))
        for a,b in itertools.permutations(range(len(u)),2):
            if outer:
                up,down = u[a][1]-u[b][0],v[b][1]-v[a][0]
            else:
                up,down = u[a][0]-u[b][1],v[b][0]-v[a][1]
            if up > 0 and down > 0:
                risk = up*down/(up+down) if randomized else min(up,down)
                if risk > gamma:
                    adj[i].add(j)
                    adj[j].add(i)
                    break
    return adj


def clique_and_coloring(adj):
    n = len(adj)
    best = []
    def clique(cl, options):
        nonlocal best
        if len(cl) > len(best):
            best = cl.copy()
        while options and len(cl) + len(options) > len(best):
            v = options.pop()
            clique(cl+[v], options & adj[v])
    clique([],set(range(n)))
    def coloring(colors,limit):
        if len(colors)==n:
            return colors
        v = max(set(range(n))-colors.keys(),key=lambda j: (len({colors[k] for k in adj[j] if k in colors}),len(adj[j]),-j))
        used = {colors[k] for k in adj[v] if k in colors}
        for c in range(min(limit,max(colors.values(), default=-1)+2)):
            if c not in used:
                candidate = coloring({**colors,v:c},limit)
                if candidate is not None:
                    return candidate
        return None
    for limit in range(len(best),n+1):
        col = coloring({v:i for i,v in enumerate(best)},limit)
        if col is not None:
            assert all(col[i]!=col[j] for i,edges in enumerate(adj) for j in edges)
            return sorted(best), [col[i] for i in range(n)]
    raise RuntimeError("complete coloring missing")


def bounds(obj):
    out = {}
    for random in (False,True):
        edges = graph_edges(obj,random)
        assert edges == graph_edges(obj,random,outer=True), "Numerical interval overlaps the conflict threshold"
        clique, col = clique_and_coloring(edges)
        out["random" if random else "deterministic"] = {
            "edges":sum(map(len,edges))//2, "clique":[list(obj["teachers"])[v] for v in clique],
            "coloring":dict(zip(obj["teachers"],col)), "witness_chromatic_number":max(col)+1}
    return out


def library_upper(width,random):
    archive = read(NATIVE/"orbits/evidence/qwen-stress.json")
    names = sorted(archive["inputs"]["candidate_npy"])
    directed, ambiguous = [], []
    for key, stages in archive["pair_stage_witnesses"].items():
        a,b = key.split("/")
        lo,hi = stages[str(width)]["sealed_maximum_conditioned_outer"]
        # Native 16 has a later sharper, independently proved static certificate.
        if key == "rom/static" and width == 16:
            header = read(NATIVE/"fullword/normalizer/evidence/ucrt-header-reader.json")
            assert header["native_sha256"] == archive["inputs"]["native_packet"]
            assert header["orientation"] == [a,b]
            header_lo,header_hi = next(iter(header["mean_signed_pair_bounds"].values()))
            lo,hi = max(lo,header_lo),min(hi,header_hi)
        if hi < 0:
            directed.append((a,b))
        if lo > 0:
            directed.append((b,a))
        down,up = max(0,-lo),max(0,hi)
        r = down*up/(down+up) if random and up+down else min(up,down)
        if r > GAMMA:
            ambiguous.append((a,b))
    patterns = set()
    for order in itertools.permutations(names):
        if all(order.index(a)<order.index(b) for a,b in directed):
            patterns.add(tuple(order.index(a)<order.index(b) for a,b in ambiguous))
    return {"ambiguous":ambiguous,"necessary_precedence":directed,"rank_patterns":len(patterns)}


def check_last_three():
    archive = read(NATIVE/"orbits/evidence/qwen-stress.json")
    eight = archive["pair_stage_witnesses"]["rom/static"]["8"]
    twelve = read(NATIVE/"fullword/normalizer/evidence/prefix12-witness.json")
    assert twelve["physical_paid_prefix_sha256"] == archive["inputs"]["prefixes"]["12"]
    for w,(negative,positive) in {8:(eight["min"]["interval"][1],eight["max"]["interval"][0]),
                                  12:(twelve["witness_interval"][1],twelve["source_interval"][0])}.items():
        u,v = -Fraction(negative),Fraction(positive)
        assert min(u,v) > Fraction(1,10000) and u*v > Fraction(1,10000)*(u+v)
        assert all(library_upper(w,r)["rank_patterns"]==2 for r in (False,True))
    assert all(library_upper(16,r)["rank_patterns"]==1 for r in (False,True))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root",type=Path)
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--width",type=int,choices=(4,6),action="append")
    args = ap.parse_args()
    if args.write and args.raw_root is None:
        ap.error("--write requires raw inputs")
    for width in args.width or (4,6):
        p = HERE / f"qwen-prefix-{width}.json"
        if args.raw_root:
            obj,row_path,row_data=regenerate(args.raw_root,width)
            obj["bounds"]=bounds(obj)
            if args.write:
                row_path.write_bytes(row_data)
                p.write_text(json.dumps(obj, indent=1)+"\n",encoding="utf-8")
            else:
                assert row_path.read_bytes() == row_data
                assert obj==read(p)
        else:
            obj=read(p)
            assert sha(HERE / f"qwen-prefix-{width}-rows.json.gz") == obj["rows_gz_sha256"]
            assert obj["bounds"]==bounds(obj)
        print(width, [(v["witness_chromatic_number"],len(v["clique"])) for v in obj["bounds"].values()],flush=True)
    for width in (4,6,8,12,16):
        print(width,[library_upper(width,r)["rank_patterns"] for r in (False,True)],flush=True)
    check_last_three()


if __name__=="__main__":
    main()

