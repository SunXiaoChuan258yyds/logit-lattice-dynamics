"""Commit actual OS sampling draws and candidate bindings before accessing any new positions."""
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
CROSS=PUBLIC/"cross-evaluator"
ROOT=next(p for p in HERE.parents if (p/"experiments/rank_native_api.py").exists())
DEPOT=ROOT.parent/"public-bpw-replay"
OCT=PUBLIC/"native-sufficiency/count-confidence/live/october"
RAW=HERE/"raw"
NAMES=("target","naive","target-B","bartowski","target-U","unsloth","oct-bartowski","i1")
MENUS=(("target","naive"),("target-B","bartowski"),("target-U","unsloth"),("oct-bartowski","unsloth","i1"))
NATIVE_KLD=dict(zip(NAMES,(".021645",".027049",".012931",".022134",".020518",".023295",".025793",".033885")))
V=248320


def read(path):
    return json.loads(path.read_bytes())


def freeze(path,data):
    blob=(json.dumps(data,indent=2,allow_nan=False)+"\n").encode()
    if path.exists():
        if path.read_bytes()!=blob:raise ValueError(f"Frozen receipt differs: {path}")
    else:
        with path.open("xb") as fp:fp.write(blob)


def file_hash(path):
    h=sha256()
    with path.open("rb") as fp:
        for b in iter(lambda:fp.read(4<<20),b""):h.update(b)
    return h.hexdigest()


def grid(seed,label,n):
    count=0
    while True:
        x=int.from_bytes(sha256(seed+label.encode()+count.to_bytes(4,"little")).digest(),"little")
        if x<2**256-(2**256%n):return x%n
        count+=1


def draw():
    destination=HERE/"draw.json"
    if destination.exists():
        raise SystemExit("Existing OS panel retained.")
    r=read(CROSS/"ranges.json")
    old=sorted(r["chunks"])
    physical={int(x.name[5:8]) for x in (DEPOT/"ranges").glob("chunk*.bin")}
    assert len(old)==16 and set(old)==physical and r["total_chunks"]==386
    pool=[c for c in range(386) if c not in old]
    all_ids=pool[:]
    seed=os.urandom(32)
    pop_frames={}
    for c in all_ids:
        jj=[]
        for s in range(8):
            a,b=384+383*s//8,384+383*(s+1)//8
            j=a+grid(seed,f"offset/{c}/{s}",b-a-3)
            jj.extend(range(j,j+4))
        pop_frames[c]=jj
    transcript=[]
    selected=[]
    for i in range(16):
        bound=len(pool)
        while True:
            x=int.from_bytes(os.urandom(2),"little")
            transcript.append(x)
            if x<65536-65536%bound: break
        selected.append(pool.pop(x%bound))
    objects=read(CROSS/"objects.json")["objects"]
    weights={k:dict(sha256=objects[k]["sha256"],size=objects[k]["size"],repo=objects[k]["repo"],
                    revision=objects[k]["revision"],file=objects[k]["filename"]) for k in NAMES[:6]}
    roster=read(PUBLIC/"sources/maker-menus.json")["groups"]["qwen3.5-4b-q4_k_m"]
    for a in roster:
        obj=a["quant"]
        k={"bartowski":"oct-bartowski","mradermacher":"i1","unsloth":"unsloth"}[obj["publisher"]]
        data=dict(sha256=obj["sha256"],size=obj["size_bytes"],repo=obj["repo"],revision=obj["revision"],file=obj["filename"])
        if k in weights:assert data==weights[k]
        weights[k]=data
    frames={}
    for c in selected:
        jj=pop_frames[c]
        pilot=sorted(jj,key=lambda j:sha256(seed+f"pilot/{c}/{j}".encode()).digest())
        frames[c]=dict(positions=jj,pilot=pilot)
    out=dict(registration="d263a65",os_frame_seed=seed.hex(),raw_os_draw_words=transcript,excluded=old,
             eligible=len(all_ids),population_frames_sha256=sha256(json.dumps(pop_frames,separators=(",",":")).encode()).hexdigest(),
             blocks=selected,frames=frames,teacher=objects["native"],range_header_sha256=r["header_sha256"],
             weights=weights,menus=MENUS,public_kld=NATIVE_KLD,public_choices=[min(m,key=lambda k:Fraction(NATIVE_KLD[k])) for m in MENUS],
             timing_order=["AB","BA","BA","AB"] if grid(seed,"timing",2)==0 else ["BA","AB","AB","BA"])
    freeze(destination,out)
    print(selected)


if __name__=="__main__":draw()
