"""Fit the matched 32-row model using the historical native scalar ledger alone."""
import ast
from fractions import Fraction as F
import gzip
from hashlib import sha256
import json
from math import lcm
from pathlib import Path
import struct
import sys

HERE=Path(__file__).resolve().parent
GAME=HERE.parent;EXT=GAME.parent;OLD=EXT/"reachable-heads-dec"
sys.path.insert(0,str(GAME))
from game import members,partitions
from transfer import block_analysis

def sha(x):return sha256(x).hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,data):
    wire=(json.dumps(data,indent=2,allow_nan=False)+"\n").encode()
    if p.exists():assert p.read_bytes()==wire
    else:p.write_bytes(wire)
def positions(seed,c):
    js=[]
    for s in range(8):
        a,b=384+383*s//8,384+383*(s+1)//8;span=b-a-3
        for k in range(2**32):
            z=int.from_bytes(sha256(seed+f"offset/{c}/{s}".encode()+k.to_bytes(4,"little")).digest(),"little")
            if z<2**256-2**256%span:break
        start=a+z%span;js.extend(range(start,start+4))
    assert len(set(js))==32
    return js

def fitted():
    draw=read(EXT/"block-holdout/draw.json");seed=bytes.fromhex(draw["os_frame_seed"])
    orig={c:positions(seed,c) for c in range(386) if c not in draw["excluded"]}
    assert sha(json.dumps(orig,separators=(",",":")).encode())==draw["population_frames_sha256"]
    assert all(orig[c]==draw["frames"][str(c)]["positions"] for c in draw["blocks"])
    js=positions(seed,147);assert 147 not in orig
    historical=read(OLD/"finite.json");metadata=read(OLD/"measurement.json")
    archive=(OLD/"native-kld.npy.gz").read_bytes();npy=gzip.decompress(archive)
    assert sha(npy)==metadata["ledger_npy_sha256"] and metadata["names"]==historical["names"]
    assert metadata["chunk"]==147 and metadata["positions"]==[384,766] and npy[:8]==b"\x93NUMPY\x01\x00"
    size=struct.unpack_from("<H",npy,8)[0];header=ast.literal_eval(npy[10:10+size].decode("ascii"))
    assert header==dict(descr="<f8",fortran_order=False,shape=(383,7,7))
    words=list(struct.iter_unpack("<49d",npy[10+size:]));assert len(words)==383
    picked=[words[j-384] for j in js];names=metadata["names"]
    def means(selected):
        return [[sum(F(row[7*t+a]) for row in selected)/len(selected) for a in range(7)] for t in range(7)]
    complete=means(words)
    assert complete==[[F(z,historical["score_units_per_nat"]) for z in row] for row in historical["score_integer_numerators"]]
    table=means(picked);unit=lcm(*(x.denominator for row in table for x in row))
    ints=[[int(x*unit) for x in row] for row in table];costs,actions,gaps=block_analysis(ints)
    opt=[]
    for k in range(1,8):
        candidates=partitions(127,k)
        scored=[(max(costs[c] for c in part),part) for part in candidates]
        best,part=min(scored)
        opt.append(dict(messages=k,partitions=len(scored),worst=str(F(best,unit)),tie_count=sum(peak==best for peak,_ in scored),
                        best_cells=list(part)))
    selected=next(v for v in opt if F(v["worst"])<=F(1,10000))
    matched=selected["best_cells"]
    published=[sum(1<<names.index(n) for n in group) for group in historical["all_nonself"]["by_messages"]["4"]["optimal_cells"]]
    def reader(cells):
        return {str(c):{str(m):a for (k,m),a in actions.items() if k==c} for c in cells}
    return dict(design_commit="a4eb163",historical_ledger_sha256=sha(archive),uncompressed_npy_sha256=sha(npy),
                positions=js,selected_f64_little_endian_sha256=sha(b"".join(struct.pack("<49d",*v) for v in picked)),names=names,
                native_mean_table=[[str(x) for x in row] for row in table],all_exhaustive_optima=opt,minimum=selected,
                frozen_reader=reader(matched),published_encoder=[int(c) for c in published],published_encoder_matched_reader=reader(published))

if __name__=="__main__":
    result=fitted();write(HERE/"train.json",result)
    print(result["positions"],result["minimum"])
