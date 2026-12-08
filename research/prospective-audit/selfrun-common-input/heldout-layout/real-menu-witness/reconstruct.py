"""Reconstruct the twelve finite little-endian FP32 rows using only the standard library."""
import argparse
from array import array
import ast
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys


HERE=Path(__file__).resolve().parent
WORK=HERE.parents[5]/"selfrun-common-input/heldout-layout/lfm350"
V=65536
ROW=struct.Struct("<"+str(V)+"f")
HEADER=44


def sha(data):
    return sha256(data).hexdigest()


def read_array(work,name,digest):
    raw=(work/(name+".npy")).read_bytes()
    assert raw[:8]==b"\x93NUMPY\x01\x00" and sha(raw)==digest
    offset=10+int.from_bytes(raw[8:10],"little")
    header=ast.literal_eval(raw[10:offset].decode("ascii"))
    assert header["shape"]==(24,V) and header["descr"]=="<f4" and not header["fortran_order"]
    assert len(raw)==offset+24*ROW.size
    return [raw[offset+i*ROW.size:offset+(i+1)*ROW.size] for i in range(12,24)]


def corpus(recipe,work):
    mats={k:read_array(work,k,h) for k,h in recipe["source_hashes"].items()}
    paid=[]
    for doc,ident in recipe["pure_files"].items():
        packet=(work/"packets"/(doc+".pure")).read_bytes()
        assert sha(packet)==ident and len(packet)==131132 and packet[:4]==b"BMPS"
        for row in range(2):
            start=HEADER+row*((len(packet)-HEADER)//2)+4
            mask=packet[start:start+V//8]
            ids=[j for j in range(V) if mask[j//8] & (1<<(j%8))]
            assert len(ids)==14337
            paid.append(ids)
    return mats,paid


def alternative(name,rec,mats,paid):
    if name=="source":return mats["teacher"]
    left,right=name.split("-")
    blocks=[]
    for i,ids in enumerate(paid):
        original=mats["teacher"][i]
        z=array("f")
        z.frombytes(original)
        if sys.byteorder!="little":z.byteswap()
        a=ROW.unpack(mats[left][i]);b=ROW.unpack(mats[right][i])
        selected=set(ids)
        order=sorted((j for j in range(V) if j not in selected),key=lambda j:(a[j]-b[j],j))
        rr=rec[name][str(i+12)]
        s=rr["recipe"]
        if s["mode"] in ("fill","split"):
            high,edge,low=struct.unpack("<3f",struct.pack("<3I",*s["bits"]))
            n=s["full"]
            for j in order:z[j]=low
            for j in order[:n]:z[j]=high
            z[order[n]]=edge
            if s["mode"]=="split":
                upper,boundary,_=struct.unpack("<3f",struct.pack("<3I",*s["upper_bits"]))
                head=order[:n] if s["arrangement"]=="objective" else sorted(order[:n])
                for j in head[:s["prefix"]]:z[j]=upper
                if s["residual_upper"]:z[order[n]]=boundary
        elif s["mode"]=="permutation":
            values=sorted((z[j] for j in order),reverse=True)
            for j,value in zip(order,values):z[j]=min(value+s["shift"],s["bound"])
        else:assert s["mode"]=="source"
        if s["mode"]!="source":assert max(z[j] for j in order)<min(z[j] for j in ids)
        if sys.byteorder!="little":z.byteswap()
        block=z.tobytes()
        assert sha(block)==rr["sha256"]
        assert all(block[4*j:4*j+4]==original[4*j:4*j+4] for j in ids)
        blocks.append(block)
    return blocks


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("world",choices=("ddd-dug","ugd-udg","source"))
    p.add_argument("--work",type=Path,default=WORK)
    p.add_argument("--out",type=Path,help="Optional fresh twelve-row .f32 output")
    args=p.parse_args()
    r=json.loads((HERE/"recipes.json").read_bytes());m,paid=corpus(r,args.work)
    result=b"".join(alternative(args.world,r["worlds"],m,paid))
    if args.out:
        with args.out.open("xb") as f:f.write(result)
    print(args.world,len(result),sha(result))
