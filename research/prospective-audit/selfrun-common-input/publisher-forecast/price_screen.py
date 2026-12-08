"""Retrospective charge for computing the frozen teacher-time screening forecast."""
import argparse
import math
import tempfile
import time
from pathlib import Path

from study import (HERE, RAW, KINDS, admitted, binding, certify, digest, directions, framehash, matrix,
                   partitions, r, read, read_packet, rounding, runtime, save, write_packet)


def price(lock):
    binding(HERE/"prediction.json",lock)
    pred, cap = read(HERE/"prediction.json"), read(HERE/"teacher-capture.json")
    f = read(HERE/"frame.json")
    start = time.perf_counter()
    env = runtime()
    rt_s = time.perf_counter()-start
    out = {}
    compile_start = time.perf_counter()
    with r.compiled_writer(r.WRITER,r.ZIG) as (emit,prov):
        compiler_s = time.perf_counter()-compile_start
        assert admitted(prov)
        rounding()
        for fam,frame in f.items():
            z = matrix(fam,"teacher",cap)
            out[fam] = {}
            for j,(d,record) in enumerate(sorted(pred["documents"][fam].items())):
                ref = z[2*j:2*j+2]
                rowhash = framehash(frame)
                v = z.shape[1]
                with tempfile.TemporaryDirectory(dir=RAW) as tmp:
                    folder = Path(tmp)
                    t = time.perf_counter()
                    probes = directions(ref)
                    pairs = {k+"/zero":(k,"zero") for k in probes if k!="zero"}
                    parts = partitions(probes)
                    probe_parts = time.perf_counter()-t
                    encoding, audit, ranges = {}, {}, {}
                    for kind in KINDS:
                        t = time.perf_counter()
                        seal = write_packet(folder,kind,d,ref,v,rowhash,env,emit)
                        encoding[kind] = time.perf_counter()-t
                        assert seal == record["seal"][kind]
                        t = time.perf_counter()
                        rows = read_packet(folder,kind,d,2,v,rowhash,seal)
                        box = certify(kind,rows,probes,pairs,parts,True)
                        ranges[kind] = {k:b[1]-b[0] for k,b in box["bounds"].items()}
                        audit[kind] = time.perf_counter()-t
                        assert ranges[kind] == record["proxy_width"][kind]
                    score = math.fsum(ranges["pure"][k]-ranges["mixed"][k] for k in ranges["pure"])/4
                    assert record["score"] == score
                out[fam][d] = dict(encode_s=encoding,proxy_read_certify_s=audit,proxy_build_partition_s=probe_parts)
    return dict(documents=out,torch_setup_s=rt_s,compiler_setup_s=compiler_s,
                scope="One supplemental replay, teacher forward measured during acquisition separately. Excludes downloading, provenance checks, forecaster process startup, temporary folder handling and external file archival.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--lock",required=True)
    parser.add_argument("--out",type=Path,default=HERE/"screen-cost.json")
    args=parser.parse_args()
    save(args.out,price(args.lock))

