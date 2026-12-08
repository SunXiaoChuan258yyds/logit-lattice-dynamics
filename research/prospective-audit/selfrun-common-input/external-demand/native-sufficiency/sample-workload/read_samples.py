"""Independent reader: score a QSAMPLE1 file using only its bytes and the registered candidates."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import struct
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"random-workload"))
from runtime import CROSS, RAW, kernel, np


def file_sha(fp):
    digest=hashlib.sha256()
    for piece in iter(lambda:fp.read(2**20),b""):
        digest.update(piece)
    return digest.hexdigest()


def parse(blob):
    if len(blob)<88 or hashlib.sha256(blob[:-32]).digest()!=blob[-32:]:
        raise ValueError("Invalid sample cache checksum")
    magic,v,n,k,bits,origin=struct.unpack_from("<8sIIII32s",blob)
    if magic!=b"QSAMPLE1" or not (0<v<=2**18 and n>0 and k>0 and bits==18):
        raise ValueError("Invalid sample header")
    stride=(18*k+7)//8
    head=56+24*n
    if head+n*stride+32!=len(blob):
        raise ValueError("Invalid sample size")
    rows={}
    for i in range(n):
        c,j,target,mass,offset=struct.unpack_from("<IIIQI",blob,56+i*24)
        if offset!=head+i*stride or (c,j) in rows or target>=v:
            raise ValueError("Invalid sample directory")
        value=int.from_bytes(blob[offset:offset+stride],"little")
        counts=Counter()
        for _ in range(k):
            idx=value & 262143
            if idx>=v or (mass==0 and idx!=0):
                raise ValueError("Out-of-range sample ID")
            counts[idx]+=1
            value >>=18
        if value:
            raise ValueError("Nonzero padding")
        rows[c,j]=target,mass,counts
    return origin.hex(),v,k,rows


def score(path,pairs):
    origin,v,k,rows=parse(path.read_bytes())
    losses={}
    with kernel() as (_,norm,_):
        for name in [n for pair in pairs for n in pair]:
            manifest=json.loads((CROSS/"forwards"/(name+".json")).read_bytes())
            loss=Fraction(0)
            seen=set()
            for rec in manifest["arrays"]:
                fp=RAW/"candidate-rows"/name/rec["file"]
                with fp.open("rb") as f:
                    if file_sha(f)!=rec["sha256"]:
                        raise ValueError("Candidate array hash mismatch")
                arr=np.load(fp,mmap_mode="r",allow_pickle=False)
                if arr.dtype!=np.dtype("<f4") or list(arr.shape)!=rec["shape"]:
                    raise ValueError("Candidate metadata mismatch")
                c=rec["chunk"]
                for pos,row_index in zip(rec["positions"],range(len(arr))):
                    if (c,pos) not in rows:
                        continue
                    target,mass,counts=rows[c,pos]
                    z=arr[row_index]
                    if len(z)!=v:
                        raise ValueError("Candidate vocabulary mismatch")
                    dot=sum(Fraction(float(z[idx]))*count for idx,count in counts.items())
                    loss+=Fraction(mass,1<<47)*(Fraction(norm(z))-dot/k)
                    seen.add((c,pos))
            if seen!=set(rows):
                raise ValueError("Incomplete candidate coverage")
            losses[name]=loss/len(rows)
    return origin,{"/".join(pair):losses[pair[0]]-losses[pair[1]] for pair in pairs}


def exact(x):
    return dict(numerator=str(x.numerator),denominator=str(x.denominator),value=float(x))


def verify():
    manifest=json.loads((HERE/"archives.json").read_bytes())
    results=json.loads((HERE/"results.json").read_bytes())
    pairs=json.loads((CROSS/"objects.json").read_bytes())["pairs"]
    out={}
    for item in manifest["archives"]:
        file=HERE/item["file"]
        with file.open("rb") as f:
            digest=file_sha(f)
        assert file.stat().st_size==item["actual_bytes"]<=item["cap"] and digest==item["all_record_sha256"][0]
        origin,contrasts=score(file,pairs)
        assert origin==manifest["source_sha256"]
        out[file.name]={n:exact(x) for n,x in contrasts.items()}
        for row in results["results"]:
            if row["cap"]==item["cap"]:
                assert row["first"]==out[file.name]["/".join(row["pair"])]
    output=dict(result_sha256=hashlib.sha256((HERE/"results.json").read_bytes()).hexdigest(),contrasts_from_physical_files=out)
    expected=HERE/"verification.json"
    if expected.exists():
        assert json.loads(expected.read_bytes())==output
    else:
        expected.write_bytes((json.dumps(output,indent=2)+"\n").encode("utf8"))
    print("Independent exact physical contrasts:",sum(map(len,out.values())))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",nargs="?",type=Path)
    args=parser.parse_args()
    if args.archive:
        _,result=score(args.archive,json.loads((CROSS/"objects.json").read_bytes())["pairs"])
        print(json.dumps({k:exact(v) for k,v in result.items()},indent=2))
    else:
        verify()
