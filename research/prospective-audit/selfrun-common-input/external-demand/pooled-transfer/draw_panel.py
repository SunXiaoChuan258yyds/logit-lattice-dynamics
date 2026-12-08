"""Bind the new OS-selected panel to the previously registered all-block coordinate frame."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
BLOCK=HERE.parent/"block-holdout"
sys.path.insert(0,str(BLOCK))
from plan import ROOT,CROSS,DEPOT,OCT,V,grid,read,freeze,file_hash

NAMES=("oct-bartowski","unsloth","i1")
def main():
    dest=HERE/"sample.json"
    if dest.exists():raise SystemExit("Existing first panel retained")
    old=read(BLOCK/"draw.json");seed=bytes.fromhex(old["os_frame_seed"]);original={}
    for c in range(386):
        if c in old["excluded"]:continue
        js=[]
        for s in range(8):
            a,b=384+383*s//8,384+383*(s+1)//8
            left=a+grid(seed,f"offset/{c}/{s}",b-a-3)
            js.extend(range(left,left+4))
        original[c]=js
    assert sha256(json.dumps(original,separators=(",",":")).encode()).hexdigest()==old["population_frames_sha256"]
    excluded=sorted(set(old["excluded"]+old["blocks"]));pool=[c for c in original if c not in excluded]
    assert len(pool)==354 and len(excluded)==32
    ids=[];words=[]
    for _ in range(32):
        n=len(pool)
        while True:
            word=int.from_bytes(os.urandom(2),"little");words.append(word)
            if word<65536-65536%n:break
        ids.append(pool.pop(word%n))
    obj=old["teacher"]
    freeze(dest,dict(registration="d891ed1",preceding_sample_commit="5d71471",preceding_sha256=file_hash(BLOCK/"draw.json"),
                     fixed_choice="unsloth",public_choice="oct-bartowski",candidates={k:old["weights"][k] for k in NAMES},
                     teacher=obj,header_sha256=old["range_header_sha256"],eligibility=354,excluded=excluded,
                     old_position_seed=seed.hex(),frame_hash=old["population_frames_sha256"],actual_srs_words=words,
                     blocks=ids,positions={c:original[c] for c in ids},scored_positions=32,full_context=768))
    print(ids)
if __name__=="__main__":main()
