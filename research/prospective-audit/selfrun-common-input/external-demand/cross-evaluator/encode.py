"""Encode the registered public sample, commit byte counts, and verify physical files."""
from collections import defaultdict
from pathlib import Path
import struct
from time import perf_counter

import numpy as np

from acquire import HERE, RAW, load, save, sha, write
from codec import frame, pack, retained, unpack


def load_frame():
    m = load(HERE/"ranges.json")
    header = (RAW/"header.bin").read_bytes()
    assert sha(header) == m["header_sha256"]
    tokens = np.frombuffer(header, dtype="<i4", offset=20).reshape(m["total_chunks"],m["context"])
    return m,tokens


def source_rows(m):
    for seg in m["segments"]:
        blob = (RAW/"ranges"/seg["file"]).read_bytes()
        assert sha(blob) == seg["sha256"] and len(blob)==seg["bytes"]
        stride=m["row_bytes"]
        for off,j in enumerate(range(seg["first"],seg["stop"])):
            yield seg["chunk"],j,blob[off*stride:(off+1)*stride]


def encode():
    m,tokens = load_frame()
    rowstats, groupmeta = [], []
    timings = defaultdict(float)
    outs, indices = {}, {}
    raw_hash=m["native_hub_sha256"]
    for c,j,row in source_rows(m):
        t = int(tokens[c,j+1])
        start=perf_counter()
        useful,n = retained(row,t)
        timings["canonicalization_s"] += perf_counter()-start
        start=perf_counter()
        full = pack(row)
        timings["lossless_pack_s"] += perf_counter()-start
        start=perf_counter()
        sparse = pack(useful)
        timings["effective_pack_s"] += perf_counter()-start
        v = m["vocabulary"]
        assert unpack(full,v)==row and unpack(sparse,v)==useful
        for mode,payload in [("native",full),("effective",sparse)]:
            d=RAW/"packets"/str(c)
            write(d/f"{j}.{mode}",payload)
        rowstats.append(dict(chunk=c,position=j,target=t,active=n,raw_bytes=len(row),
            lossless_bytes=len(full),effective_bytes=len(sparse),native_sha256=sha(row),
            lossless_sha256=sha(full),effective_sha256=sha(sparse)))
    by_id={(r["chunk"],r["position"]):r for r in rowstats}
    for key,c,jj in ([("sample",i,m["sample"][str(i)]) for i in m["chunks"]]+
            [("full",m["entire_chunk"],range(m["context"]//2,m["context"]-1))]):
        ts = [int(tokens[c,j+1]) for j in jj]
        prefix=frame(c,jj,ts,raw_hash,m["vocabulary"])
        result = dict(frame=key,chunk=c,rows=len(ts),header_bytes=len(prefix),unit="bytes")
        result["raw_bytes"]=len(prefix)+sum(by_id[c,j]["raw_bytes"] for j in jj)
        for mode in ["native","effective"]:
            # Keep the independent row packets as the only permanent physical copy.
            # Hashing the complete frame in decode order verifies the charged lengths.
            import hashlib
            h=hashlib.sha256(prefix)
            size=len(prefix)
            for j in jj:
                data=(RAW/"packets"/str(c)/f"{j}.{mode}").read_bytes()
                h.update(data)
                size+=len(data)
            result[mode+"_sha256"]=h.hexdigest()
            result[mode+"_bytes"]=size
        groupmeta.append(result)
    save(HERE/"encoded.json", dict(format="4-byte length, tag, native scale/minimum, encoded uint16 lanes; shared context by immutable source reference", 
        selected_rows=rowstats, groups=groupmeta))
    if not (RAW/"encode-time.json").exists():
        save(RAW/"encode-time.json",dict(timings, rows=len(rowstats)))
    print(len(rowstats),"unique native rows;",len(groupmeta),"registered frames")
    a=[r for r in groupmeta if r["frame"]=="sample"]
    for mode in ["native_bytes","effective_bytes"]:
        print(mode, sum(r[mode] for r in a), "median/raw",np.median([r[mode]/r["raw_bytes"] for r in a]))


if __name__=="__main__":
    encode()
