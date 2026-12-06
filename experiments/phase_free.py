"""Recompute phase-free audit decisions, nominal intervals and block-read costs."""
import csv
import hashlib
import math
import struct
import argparse
import gzip
from pathlib import Path

import numpy as np

from phase_read import layout

CACHE = Path("build/strong-cache")
RESULTS = Path("results/advice")
DRAWS = (2, 16, 64, 256)
RISK = .05
BUDGET = .01
HEAD = struct.Struct("<HBff")
SAMPLE = struct.Struct("<HBhh")
HEADER = struct.Struct("<6d")


def compile_reference(z, head_count):
    p, low, lo, hi, _ = layout(z)
    za, zb = p @ np.exp(lo), p @ np.exp(hi)
    a, b = 1 / zb, 1 / za
    gain = p * np.exp(lo) * np.expm1(hi-lo)
    width = p * (hi-lo)
    ca, cb = a*gain-width, b*gain-width
    sens = np.maximum(abs(ca), abs(cb))
    head = np.argsort(-sens, kind="stable")[:head_count]
    head_bytes = bytearray()
    guard = 1e-10
    for i in head:
        head_bytes.extend(HEAD.pack(i, low[i], ca[i], cb[i]))
        guard += .5*max(abs(float(np.float32(ca[i]))-ca[i]), abs(float(np.float32(cb[i]))-cb[i]))
    sens[head] = 0
    assert 0 < sens.max() and a < b and len(p) < 65536
    w = np.ceil(sens/sens.max() * 2**40).astype(np.int64)
    cdf = np.cumsum(w)
    total = int(cdf[-1])
    R = np.max(np.divide(sens*total, w, out=np.zeros_like(sens), where=w>0))
    header = HEADER.pack(a, b, (za+zb)/2, p@((lo+hi)/2), R, guard+R/(4*32767))
    return (p, low, lo, hi), (header, head_bytes, low, ca, cb, w, cdf)


def sample_records(compiled, model, row, rep):
    header, head_bytes, low, ca, cb, w, cdf = compiled
    R = HEADER.unpack(header)[4]
    total = int(cdf[-1])
    message = f"readback.diagnostic.v1/{model}/{row}/{rep}".encode()
    seed = int.from_bytes(hashlib.sha256(message).digest()[:16], "big")
    generator = np.random.default_rng(seed)
    idx = np.searchsorted(cdf, generator.integers(0, total, max(DRAWS), dtype=np.int64), side="right")
    body = bytearray()
    for i in idx:
        q = w[i]/total
        u, v = round(ca[i]/q/R*32767), round(cb[i]/q/R*32767)
        body.extend(SAMPLE.pack(i, low[i], u, v))
    return header, head_bytes, body


def minimum(a, b, zm, mm, left, right):
    slope = (right-left)/(b-a)
    t = np.clip(1/(zm+slope), a, b) if zm+slope>0 else b
    return float(t*zm-math.log(t)-1-mm+left+(t-a)*slope)


def read_packet(advice, stream, offset, length):
    header, head, sample = advice
    a, b, zm, mm, R, guard = HEADER.unpack(header)
    blocks = {}
    def sign(i, low):
        group = i//64
        if group not in blocks:
            stream.seek(offset+32*group)
            blocks[group] = stream.read(min(32, length-32*group))
        code = (blocks[group][(i%64)//2] >> (4*(i%2))) & 15
        assert code in (low,low+1)
        return int(code!=low)-.5

    left = right = 0.
    for i, low, u, v in HEAD.iter_unpack(head):
        s = sign(i, low)
        left += s*u
        right += s*v
    estimate0 = minimum(a,b,zm,mm,left,right)
    base = len(head)>0 and abs(estimate0-BUDGET)>R/2+guard
    head_blocks = len(blocks)
    report = {}
    us, vs = [], []
    for k,(i,low,u,v) in enumerate(SAMPLE.iter_unpack(sample),1):
        s = sign(i,low)
        us.append(s*u*R/32767)
        vs.append(s*v*R/32767)
        if k in DRAWS:
            estimate = minimum(a,b,zm,mm,left+np.mean(us),right+np.mean(vs))
            radius = R*math.sqrt(math.log(4/RISK)/(2*k))+guard
            decision = estimate0>BUDGET if base else (estimate>BUDGET if abs(estimate-BUDGET)>radius else None)
            report[k] = (decision, head_blocks if base else len(blocks), radius)
    return base, head_blocks, report


def run(model, head_count, writer):
    path = CACHE/("advice-packets-"+model+".bin")
    with (RESULTS/(model+"-records.csv")).open(encoding="utf8", newline="") as f:
        records = [r for r in csv.DictReader(f) if r["case"]=="primary"]
    assert len(records) == 384
    measures = []
    with np.load(CACHE/("advice-"+model+".npz"), allow_pickle=False) as data, \
         path.open("rb",buffering=0) as full, path.open("rb",buffering=0) as reader:
        for row,z in enumerate(data["scores"]):
            (p,low,lo,hi), compiled = compile_reference(z,head_count)
            size = (len(p)+1)//2
            for rep in range(4):
                # Reference indices are independent of packet contents. The scorer has a separate handle.
                advice = sample_records(compiled,model,row,rep)
                offset = full.tell()
                base, head_blocks, report = read_packet(advice,reader,offset,size)
                raw = full.read(size)
                record = records[4*row+rep]
                assert str(data["article_id"][row])==record["essay"] and str(data["position"][row])==record["position"] and int(record["rep"])==rep
                assert hashlib.sha256(raw).hexdigest()==record["sha256"]
                octets = np.frombuffer(raw,np.uint8)
                codes = np.column_stack((octets&15,octets>>4)).ravel()[:len(p)]
                assert np.all((codes==low)|((codes==low+1)&(hi>lo)))
                e = np.where(codes==low,lo,hi)
                truth = float(np.log1p(p@np.expm1(e))-p@e)
                assert abs(truth-float(record["kl"]))<1e-10
                line = [base,head_blocks,abs(truth-BUDGET),HEADER.unpack(advice[0])[4]]
                for k in DRAWS:
                    decision, reads, radius = report[k]
                    writer.writerow([model, record["essay"], record["position"], rep, record["sha256"],
                                     head_count, k, truth, int(base), head_blocks,
                                     "abstain" if decision is None else int(decision), reads, radius])
                    line.extend((decision is not None,decision is not None and decision!=(truth>BUDGET),
                                 reads,radius,abs(truth-BUDGET)>2*radius))
                measures.append(line)
    a = np.asarray(measures)
    print(model,"H",head_count,"base",int(a[:,0].sum()),"head-blocks",round(a[:,1].mean(),2),
          "median-margin",round(np.median(a[:,2]),8),"median-R",round(np.median(a[:,3]),8))
    for j,k in enumerate(DRAWS):
        x = a[:,4+5*j:9+5*j]
        print(k,"decisions",int(x[:,0].sum()),"incorrect",int(x[:,1].sum()),"staged-blocks",round(x[:,2].mean(),2),
              "median-radius",round(np.median(x[:,3]),8),"outside-two-radii",int(x[:,4].sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    CACHE = args.cache
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["model", "essay", "position", "rep", "packet_sha256", "head", "draws",
                         "true_kl", "head_decides", "head_reads", "decision", "staged_reads", "radius"])
        for model in ("distilgpt2", "opt-125m", "pythia-1b"):
            for h in (0, 16, 64, 104, 256, 418):
                run(model, h, writer)
