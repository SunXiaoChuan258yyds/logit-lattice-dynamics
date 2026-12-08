"""Reveal committed block predictions through the upstream row loop, checking all twelve scalars."""
from fractions import Fraction as F
from hashlib import sha256
from io import BytesIO
import gzip
import json
import struct
import subprocess
import sys

from plan import HERE,RAW,ROOT,DEPOT,CROSS,OCT,NAMES,MENUS,V,freeze,read,file_hash
from seal_records import native_row,oracle,unpack,np
from predict import indexes,candidates,meter

def locked_predictions():
    spec=(HERE/"predictions.json").relative_to(ROOT).as_posix()
    revision=subprocess.check_output(["git","log","-1","--format=%H","--",spec],cwd=ROOT,text=True).strip()
    if not revision:raise RuntimeError("Native revelation must follow a committed prediction")
    if subprocess.check_output(["git","show",revision+":"+spec],cwd=ROOT)!=(HERE/"predictions.json").read_bytes():
        raise ValueError("Uncommitted change in predictions")
    return revision

def exact_prefix(c,source):
    blob=(HERE/"messages"/f"{c}.exact").read_bytes()
    assert blob[:8]==b"EXACT032" and sha256(blob[:-32]).digest()==blob[-32:]
    tag,v,ident,n,oid=struct.unpack_from("<4sIII32s",blob,8)
    assert tag==b"BPC1" and v==V and ident==c and oid.hex()==source
    cursor=56
    pairs=[struct.unpack_from("<II",blob,cursor+8*i) for i in range(n)]
    cursor+=8*n;rows={}
    for j,target in pairs:
        length=4+struct.unpack_from("<I",blob,cursor)[0]
        rows[j]=(target,unpack(blob[cursor:cursor+length],v));cursor+=length
    assert cursor==len(blob)-32
    return rows

def packed(native):
    return struct.pack("<12d",*(native[k] for k in oracle.NAMES))

def old_pilot(machine,tokens):
    positions=list(range(384,416));scores={}
    for name in NAMES[:6]:
        vals={r["position"]:r["kld"] for r in read(CROSS/"scores"/(name+".json"))["rows"] if r["chunk"]==147}
        scores[name]=[vals[j] for j in positions]
    old={r["position"]:r for r in read(OCT/"native-rows.json")}
    assert scores["unsloth"]==[old[j]["B"]["kld"] for j in positions]
    scores["oct-bartowski"]=[old[j]["A"]["kld"] for j in positions]
    # The only extra calibration forward. Existing native ranges held 12 consecutive rows each.
    manifest=read(HERE/"forwards/i1.json")
    receipt,=[r for r in manifest["arrays"] if r["chunk"]==147]
    path=RAW/"candidates/i1/147.npy"
    assert receipt["positions"]==positions and file_hash(path)==receipt["sha256"]
    z=np.load(path,allow_pickle=False,mmap_mode="r");segs=read(CROSS/"ranges.json")["segments"]
    costs=dict(candidate_array_bytes=path.stat().st_size,source_bytes_read=0,source_opens=0,
               informative_source_bytes=len(positions)*496648)
    scores["i1"]=[];cached={}
    for idx,j in enumerate(positions):
        s=next(r for r in segs if r["chunk"]==147 and r["first"]<=j<r["stop"])
        if s["file"] not in cached:
            whole=(DEPOT/"ranges"/s["file"]).read_bytes()
            assert sha256(whole).hexdigest()==s["sha256"]
            cached[s["file"]]=whole;costs["source_bytes_read"]+=len(whole);costs["source_opens"]+=1
        offset=(j-s["first"])*496648
        raw=cached[s["file"]][offset:offset+496648]
        scores["i1"].append(machine.score(z[idx],raw,int(tokens[147,j+1]))["kld"])
    choices=[min(menu,key=lambda k:(sum(map(F,scores[k])),k)) for menu in MENUS]
    return dict(chunk=147,positions=positions,per_position_kld=scores,choices=choices,cost=costs)

def reveal():
    revision=locked_predictions()
    plan,public,signed=indexes()
    teacher=read(HERE/"teacher.json");sealed=read(HERE/"sealed.json")["blocks"]
    header=(DEPOT/"header.bin").read_bytes();assert sha256(header).hexdigest()==plan["range_header_sha256"]
    tokens=np.frombuffer(header,dtype="<i4",offset=20).reshape(386,768)
    ledger=bytearray();order=[];verified=0;sparse=0
    with oracle.compiled_oracle() as machine:
        pilot=old_pilot(machine,tokens)
        for c in plan["blocks"]:
            arrays=candidates(NAMES,c,signed,meter());js=plan["frames"][str(c)]["positions"]
            source=teacher["source_sha256"]
            exact=exact_prefix(c,source)
            assert list(exact)==sealed[str(c)]["exact_positions"]
            for idx,j in enumerate(js):
                t=int(tokens[c,j+1]);raw=native_row(teacher["captured"],c,j)
                _,lp,ids=oracle.subset(raw,V)
                for name in NAMES:
                    z=arrays[name][idx]
                    original=machine.score(z,raw,t)
                    actual=packed(original)
                    assert actual==packed(machine.sparse_score(z,ids,lp[ids],t,float(lp[t]),int(lp.argmax())))
                    sparse+=12
                    if j in exact:
                        pt,row=exact[j];assert pt==t and actual==packed(machine.score(z,row,pt))
                        verified+=12
                    ledger.extend(actual)
                order.append([c,j,t])
            print("native block",c,flush=True)
        meta=machine.metadata
    binary=bytes(ledger);compressed=gzip.compress(binary,compresslevel=9,mtime=0)
    destination=HERE/"native-fields.f64.gz"
    if destination.exists():
        assert gzip.decompress(destination.read_bytes())==binary
    else:
        with destination.open("xb") as fp:fp.write(compressed)
    freeze(HERE/"reveal.json",dict(prediction_commit=revision,prediction_sha256=file_hash(HERE/"predictions.json"),
        source=source,layout="For each [chunk,position,target] in order, for each listed candidate, little-endian 12 consecutive binary64 scalars.",rows=order,
        candidates=list(NAMES),fields=list(oracle.NAMES),uncompressed_bytes=len(binary),
        uncompressed_sha256=sha256(binary).hexdigest(),gzip_sha256=file_hash(destination),scalar_oracle=meta,
        sparse_fields_checked=sparse,exact_prefix_fields_checked=verified,pilot=pilot))

if __name__=="__main__":reveal()
