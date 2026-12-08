"""Independent restoring reader for QCOUNT01 rule 2; verify exact scores from the three physical count files."""
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import sys
import zlib

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent.parent/"random-workload"))
from runtime import CROSS,RAW,kernel,np

RATES=(310400,155200,77600)


def varint(b,i):
    n=0
    for shift in range(0,35,7):
        v=b[i];i+=1
        n|=(v&127)<<shift
        if v<128:
            assert n<2**32
            return n,i
    raise ValueError("Invalid varint")


def decode(path, expected_v=248320, expected_rows=64):
    blob=path.read_bytes()
    assert sha256(blob[:-32]).digest()==blob[-32:]
    r=io.BytesIO(blob[:-32])
    magic,rule,q,frames=struct.unpack("<8sBII",r.read(17))
    assert magic==b"QCOUNT01" and rule in (1,2)
    out={}
    for _ in range(frames):
        tag,v,c,n,origin=struct.unpack("<4sIII32s",r.read(48))
        assert tag==b"BPC1" and v==expected_v
        coords=[struct.unpack("<II",r.read(8)) for _ in range(n)]
        for j,t in coords:
            length,=struct.unpack("<I",r.read(4))
            row=io.BytesIO(r.read(length))
            draws,=struct.unpack("<I",row.read(4)) if rule==2 else (0,)
            mass,nnz,kind=struct.unpack("<QIB",row.read(13))
            payload=zlib.decompress(row.read())
            if kind==0:
                i=0;key=-1
                counts={}
                for _ in range(nnz):
                    gap,i=varint(payload,i); value,i=varint(payload,i)
                    key+=gap
                    assert gap>0 and value>0 and key<v
                    counts[key]=value
                assert i==len(payload)
            elif kind==1:
                assert len(payload)==4*v
                dense=np.frombuffer(payload,dtype="u1").reshape(4,v).T.copy().view("<u4").ravel()
                counts={int(k):int(dense[k]) for k in np.flatnonzero(dense)}
            else:
                raise ValueError("Invalid wire codec")
            assert len(counts)==nnz and (c,j) not in out
            if rule==2:
                assert sum(counts.values())==draws==(max(1,round(F(q*mass,1<<47))) if mass else 0)
            out[c,j]=(t,mass,draws,counts)
    assert not r.read(1) and len(out)==expected_rows
    return rule,q,out,sha256(blob).hexdigest()


def rational(x):
    return dict(value=float(x),numerator=str(x.numerator),denominator=str(x.denominator))


def run():
    result=json.loads((HERE/"results.json").read_bytes())
    docs={q:decode(HERE/result["fixed"][str(q)]["archive_first"]) for q in RATES}
    docs[0]=decode(HERE.parent.parent/"random-workload/nearest.rwc")
    pairs=json.loads((CROSS/"objects.json").read_bytes())["pairs"]
    first={}; chunks=defaultdict(F); ids=set(docs[RATES[0]][2])
    with kernel() as (_,normalizer,env):
        assert env==result["runtime"]
        for name in (n for p in pairs for n in p):
            manifest=json.loads((CROSS/"forwards"/(name+".json")).read_bytes())
            seen=set()
            for rec in manifest["arrays"]:
                fn=RAW/"candidate-rows"/name/rec["file"]
                with fn.open("rb") as f:
                    h=sha256()
                    for b in iter(lambda:f.read(1<<20),b""):h.update(b)
                assert h.hexdigest()==rec["sha256"]
                arr=np.load(fn,mmap_mode="r",allow_pickle=False)
                assert arr.dtype==np.dtype("<f4") and list(arr.shape)==rec["shape"]
                for off,j in enumerate(rec["positions"]):
                    key=(rec["chunk"],j)
                    if key not in ids:continue
                    seen.add(key)
                    z=arr[off]; C=F(normalizer(z))
                    for rate,(rule,q,rows,h) in docs.items():
                        _,mass,r,counts=rows[key]
                        weighted=sum(F(float(z[k]))*n for k,n in counts.items())
                        M=F(mass,1<<47)
                        if rule==2:
                            loss=M*(C-weighted/r) if r else F(0)
                        else:
                            mid=(F(float(z.min()))+F(float(z.max())))/2
                            loss=M*(C-mid)-(weighted-mid*sum(counts.values()))/q
                        chunks[rate,name,key[0]]+=loss/4
            assert seen==ids
    panel_chunks=sorted({c for c,j in ids})
    near={}
    for rate,(rule,q,rows,h) in docs.items():
        losses={n:sum(chunks[rate,n,c] for c in panel_chunks)/16 for p in pairs for n in p}
        contrasts={"/".join(p):rational(losses[p[0]]-losses[p[1]]) for p in pairs}
        if rate:
            data=result["fixed"][str(rate)]
            assert {n:rational(y) for n,y in losses.items()}==data["first_physical_losses"]
            assert [contrasts["/".join(p)] for p in pairs]==[m["first"] for m in data["menus"]]
            assert h==data["wire_sha256"][0]
        else:
            ctrl=json.loads((HERE.parent.parent/"random-workload/results.json").read_bytes())
            assert [contrasts["/".join(p)] for p in pairs]==[m["physical_nearest"]["contrast"] for m in ctrl["pairs"]]
            near={"/".join(p):{str(c):rational(chunks[0,p[0],c]-chunks[0,p[1],c]) for c in panel_chunks} for p in pairs}
        first[str(rate)]=dict(wire_sha256=h,losses={n:rational(v) for n,v in losses.items()},contrasts=contrasts)
    out=dict(results_sha256=sha256((HERE/"results.json").read_bytes()).hexdigest(),restored=first,nearest_by_chunk=near)
    receipt=HERE/"verification.json"
    if receipt.exists():
        assert json.loads(receipt.read_bytes())==out
    else:
        receipt.write_bytes((json.dumps(out,indent=2)+"\n").encode())
    print("Restored 18 multinomial candidate losses and 9 paired exact contrasts; also checked 3 exact nearest contrasts")


if __name__=="__main__":
    run()
