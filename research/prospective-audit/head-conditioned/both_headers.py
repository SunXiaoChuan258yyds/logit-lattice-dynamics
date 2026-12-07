"""Additional free-information baseline using the existing native maximum and certified normalizer header."""
import json
import time
import sys
from pathlib import Path
import numpy as np

from select_documents import HERE,canonical,digest
sys.path[:0]=[str(HERE.parent/"native/fullword/normalizer"),str(HERE.parent/"native")]
from normalizer import bounds_from_codes,header_mass,header_radius
from native_intervals import unpack


def run():
    tp=json.loads((HERE/"teacher-packets.json").read_bytes())
    cp=json.loads((HERE/"candidate-rows.json").read_bytes())["models"]
    original=json.loads((HERE/"outcomes.json").read_bytes())["decisions"]
    # Audit the exact UCRT version used by the compiler wrapper.
    import os,hashlib
    with (Path(os.environ["SystemRoot"])/"System32/ucrtbase.dll").open("rb") as f:ucrt=hashlib.sha256(f.read()).hexdigest()
    if ucrt!="dedb7611e1abc1ff3852dcac3d4c93a048d729e25b061973b9969f22698f14ca":
        raise ValueError("Unsupported UCRT build for the header arithmetic audit")
    radius=header_radius(6e-6,1e-7,49152)
    out=[]
    for j,row in enumerate(tp["models"]["teacher"]["rows"]):
        name=row["document"]
        for bits in (4,6,8):
            e=row["bits"][str(bits)];packet=(HERE/"data"/e["file"]).read_bytes()
            if digest(packet[:-4])!=e["native_sha256"]:raise ValueError("Wrong native bytes")
            scale,minimum,codes=unpack(packet[:-4],49152,bits)
            mass=header_mass(minimum,radius)
            for x in [d for d in original if d["document"]==name and d["bits"]==bits]:
                values=[]
                for pub in x["pair"]:
                    rr=cp[pub]["rows"][j];path=HERE/"data"/rr["row"]
                    if digest(path.read_bytes())!=rr["row_sha256"]:raise ValueError("Wrong candidate")
                    values.append(np.load(path,allow_pickle=False))
                interval,anchors=bounds_from_codes(scale,codes,bits,*values,{"both":mass})
                interval=interval["both"]
                if interval[0]>x["dense"][0] or interval[1]<x["dense"][1]:
                    raise ValueError("Header bound discrepancy")
                out.append({"document":name,"bits":bits,"pair":x["pair"],"bounds":interval,"eligible_peaks":anchors})
    return {"ucrt_sha256":ucrt,"header_log_radius":radius,"rows":out,"counts":{
        str(b):sum(r["bounds"][0]>.0001 or r["bounds"][1]<-.0001 for r in out if r["bits"]==b)
        for b in (4,6,8)}}


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");a=p.parse_args()
    record=run();raw=canonical(record);out=HERE/"both-headers.json"
    if a.verify:
        if out.read_bytes()!=raw:raise ValueError("Header replay differs")
    else:
        with out.open("xb") as f:f.write(raw)
    print(record["counts"],digest(raw))
