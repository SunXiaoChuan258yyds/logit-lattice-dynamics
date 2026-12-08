"""Sparse physical scoring wire and independent all-field parity on public rows."""
import argparse
import hashlib
import struct
import sys
from time import perf_counter, process_time

import numpy as np

from acquire import HERE, RAW, load, save, write
from codec import unpack
from encode import load_frame, source_rows

sys.path.insert(0,str(HERE.parent/"native-sufficiency"))
from native_oracle import compiled_oracle, subset


def service_pack(row, target, v):
    _,lp,ids=subset(row,v)
    n=len(ids)
    # Literal baseline and every alternative pay the same mode byte.
    literal=b"R"+row
    bitmap_bytes=(v+7)//8
    if 12+4*n+min(bitmap_bytes,4*n)>=len(row):
        return literal
    params=struct.pack("<IIf",n,int(np.argmax(lp)),float(lp[target]))
    if 4*n<bitmap_bytes:
        return b"I"+params+ids.tobytes()+lp[ids].tobytes()
    mask=np.zeros(v,dtype="u1")
    mask[ids]=1
    return b"B"+params+np.packbits(mask,bitorder="little").tobytes()+lp[ids].tobytes()


def service_read(packet,v):
    tag=packet[:1]
    if tag==b"R":
        if len(packet)!=1+8+2*(v+v%2):
            raise ValueError("Incomplete literal row")
        return (True,memoryview(packet)[1:])
    count,top,lp_t=struct.unpack_from("<IIf",packet,1)
    if tag==b"I":
        end=13+4*count
        ids=np.frombuffer(packet,dtype="<i4",count=count,offset=13)
    elif tag==b"B":
        end=13+(v+7)//8
        mask=np.unpackbits(np.frombuffer(packet,dtype="u1",count=end-13,offset=13),bitorder="little")[:v]
        ids=np.flatnonzero(mask).astype("<i4")
    else:
        raise ValueError("Unknown serving layout")
    if len(packet)!=end+4*count or len(ids)!=count or top>=v:
        raise ValueError("Invalid serving dimensions")
    logs=np.frombuffer(packet,dtype="<f4",offset=end,count=count)
    return (False,(ids,logs,lp_t,top))


def score(oracle,mode,opened,z,target):
    if mode=="service":
        literal,parts=opened
        if not literal:
            ids,lp,lp_t,top=parts
            return oracle.sparse_score(z,ids,lp,target,lp_t,top)
        return oracle.score(z,parts,target)
    return oracle.score(z,opened,target)


def bits(scores):
    return np.array(list(scores.values()),dtype="<f8").tobytes()


def prepare():
    m, tokens=load_frame()
    v=m["vocabulary"]
    probes=[np.zeros(v,dtype="<f4"), ((np.arange(v,dtype="i4")*8191 % 1031)-515).astype("<f4")/91]
    records,prices=[],[]
    with compiled_oracle() as oracle:
        for c,j,row in source_rows(m):
            target=int(tokens[c,j+1])
            t0,c0=perf_counter(),process_time()
            payload=service_pack(row,target,v)
            cpu,elapsed=process_time()-c0,perf_counter()-t0
            prices.append(dict(chunk=c,position=j,writer_wall_s=elapsed,writer_cpu_s=cpu))
            d=RAW/"packets"/str(c)
            write(d/f"{j}.service",payload)
            if j in m["sample"][str(c)]:
                write(d/f"{j}.raw",row)
            src=service_read(payload,v)
            native=unpack((d/f"{j}.native").read_bytes(),v)
            eff=unpack((d/f"{j}.effective").read_bytes(),v)
            assert native==row
            for z in probes:
                expected=bits(oracle.score(z,row,target))
                if bits(oracle.score(z,eff,target))!=expected or bits(score(oracle,"service",src,z,target))!=expected:
                    raise ValueError(f"Synthetic parity failure on {c}:{j}")
            records.append(dict(chunk=c,position=j,bytes=len(payload),mode=payload[:1].decode(),
                                sha256=hashlib.sha256(payload).hexdigest()))
        save(HERE/"service-records.json",dict(oracle=oracle.metadata,probes=2,rows=records))
    if not (RAW/"service-writer-times.json").exists():
        save(RAW/"service-writer-times.json",prices)
    print(len(records),"rows, two probes each, 12 IEEE fields per score",flush=True)


if __name__=="__main__":
    prepare()
