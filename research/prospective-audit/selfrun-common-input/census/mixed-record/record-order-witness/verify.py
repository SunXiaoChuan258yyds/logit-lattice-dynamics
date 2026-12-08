"""Portable independent decoder, coordinate-order check, and Decimal probability verification."""
import argparse
import ast
from collections import Counter
from decimal import Context, Decimal, Inexact, ROUND_FLOOR, ROUND_CEILING
import gzip
import hashlib
import json
from pathlib import Path
import struct

HERE=Path(__file__).resolve().parent
SEAL="37b312917d42c8aab5a0bd1699276b3498e89142"
HEADER=struct.Struct("<4sII32s")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_row(work,family,receipt):
    path=work/family/"teacher.npy"
    data=path.read_bytes()
    assert sha(data)==receipt["teacher_npy_sha256"] and data[:8]==b"\x93NUMPY\x01\x00"
    header_size=struct.unpack_from("<H",data,8)[0]
    meta=ast.literal_eval(data[10:10+header_size].decode("ascii"))
    assert meta["descr"]=="<f4" and not meta["fortran_order"] and meta["shape"][0]==24
    v=meta["shape"][1]
    pos=10+header_size
    raw=data[pos:pos+4*v]
    assert sha(raw)==receipt["original_row_fp32_sha256"]
    return raw,struct.unpack("<%df"%v,raw)


def read_frame(path,kind,v,receipt,rhash):
    raw=path.read_bytes()
    n=2
    tag=hashlib.sha256(bytes.fromhex(rhash)+b"\x00doc01").digest()
    assert HEADER.unpack_from(raw)==(b"BMPS" if kind=="pure" else b"BMIX",n,v,tag)
    assert len(raw)==receipt["bytes"] and sha(raw)==receipt["sha256"]
    offset=HEADER.size
    if kind=="mixed":
        scale=struct.unpack_from("<f",raw,offset)[0]
        assert 2**-30<=scale<=32/65535
        packed=raw[offset+8:offset+8+v//2]
        codes=[(packed[i//2]&15 if i%2 else packed[i//2]>>4) for i in range(v)]
        offset+=8+v//2
    else:
        codes=None
        offset+=4
    maskbytes=(v+7)//8
    mask=raw[offset:offset+maskbytes]
    ids=[i for i in range(v) if mask[i//8]&(1<<(i%8))]
    assert len(ids)==receipt["k"]
    vals=struct.unpack_from("<%df"%len(ids),raw,offset+maskbytes)
    return dict(zip(ids,vals,strict=True)),codes


def probability_enclosure(z):
    nearest=Context(prec=55)
    exact=Context(prec=80)
    exact.traps[Inexact]=True
    down=Context(prec=55,rounding=ROUND_FLOOR)
    up=Context(prec=55,rounding=ROUND_CEILING)
    peak=Decimal.from_float(max(z))
    bounds={}
    low=[]
    high=[]
    for x in z:
        if x not in bounds:
            shifted=exact.subtract(Decimal.from_float(x),peak)
            y=nearest.exp(shifted)
            bounds[x]=(nearest.next_minus(y),nearest.next_plus(y))
        a,b=bounds[x]
        low.append(a)
        high.append(b)
    def add(numbers,ctx):
        total=Decimal(0)
        for x in numbers:
            total=ctx.add(total,x)
        return total
    total_lo=add(low,down)
    total_hi=add(high,up)
    def enclose(pairs):
        a=down.subtract(add((low[i] for i,j in pairs),down),add((high[j] for i,j in pairs),up))
        b=up.subtract(add((high[i] for i,j in pairs),up),add((low[j] for i,j in pairs),down))
        assert 0<a<=b
        return down.divide(a,total_hi),up.divide(b,total_lo)
    return enclose


def verify(family,work,records):
    data=json.loads(gzip.decompress((records/(family+".json.gz")).read_bytes()))
    assert data["protocol"]==SEAL and data["family"]==family
    raw,z=read_row(work,family,data)
    folder=work/"bitmap-control/census"/family
    for fmt,digests in data["all_document_hashes"].items():
        assert len(digests)==12 and all(sha((folder/(f"doc{j:02d}."+fmt)).read_bytes())==h for j,h in enumerate(digests,1))
    pure,_=read_frame(folder/"doc01.pure","pure",len(z),data["doc01_receipts"]["pure"],data["rowhash"])
    mixed,codes=read_frame(folder/"doc01.mixed","mixed",len(z),data["doc01_receipts"]["mixed"],data["rowhash"])
    outside=Counter(codes[i] for i in range(len(z)) if i not in pure and i not in mixed)
    assert data["doc01_receipts"]["pure"]["bytes"]==data["doc01_receipts"]["mixed"]["bytes"]
    enclose=probability_enclosure(z)
    answer={"native_bins_outside_both":dict(outside),"pure_head":len(pure),"mixed_head":len(mixed),
            "bytes_each":data["doc01_receipts"]["pure"]["bytes"],"directions":{}}
    for direction,case in data["cases"].items():
        got={}
        checked=case["attempts"]
        successes=[x for x in checked if "lower_bounds" in x]
        assert len(successes)==case["successes"] and sum(len(x["proposals"]) for x in checked)==case["complete_proposals_before_deduplication"]
        for x in checked:
            for fmt,ok in x["byte_equal"].items():
                assert (x["doc01_sha256"][fmt]==data["doc01_receipts"][fmt]["sha256"])==ok
        for label,best in case["best"].items():
            pairs=best["coordinates"]
            packed=b"".join(struct.pack("<ii",i,j) for i,j in pairs)
            assert sha(packed)==best["coordinate_sha256"] and len(set(n for pair in pairs for n in pair))==2*len(pairs)
            allowed=[x for x in successes if label=="all" or x["pairs"]==1]
            assert max(allowed,key=lambda x:x["lower_bounds"]["1"]["signed_mass_violation_lower"])["trial"]==best["trial"]
            changed=bytearray(raw)
            for i,j in pairs:
                assert z[i]>z[j] and i not in mixed and j not in mixed
                if direction=="A":
                    assert codes[i]==codes[j] and pure[i]>pure[j]
                else:
                    assert i not in pure and j not in pure and codes[i]>codes[j]
                changed[4*i:4*i+4],changed[4*j:4*j+4]=changed[4*j:4*j+4],changed[4*i:4*i+4]
            assert sha(changed)==best["alternative_row_sha256"]
            lo,hi=enclose(pairs)
            orig=best["original_KL_minus_plus"]
            swapped=best["exchanged_KL_minus_plus"]
            down=Context(prec=75,rounding=ROUND_FLOOR)
            up=Context(prec=75,rounding=ROUND_CEILING)
            half_lo=down.divide(lo,Decimal(2))
            half_hi=up.divide(hi,Decimal(2))
            assert Decimal.from_float(orig[0])<=half_lo<=half_hi<=Decimal.from_float(orig[1])
            assert Decimal.from_float(swapped[0])<=half_hi.copy_negate()<=half_lo.copy_negate()<=Decimal.from_float(swapped[1])
            assert best["byte_equal"][case["protected"]] and not best["byte_equal"]["pure" if case["protected"]=="mixed" else "mixed"]
            for n,b in best["lower_bounds"].items():
                assert Decimal.from_float(b["signed_mass_violation_lower"])<=down.divide(lo,Decimal(n))
                assert Decimal.from_float(b["directed_TV_distance_lower"])<=down.divide(lo,Decimal(2*int(n)))
                assert Decimal.from_float(b["deterministic_regret_gap_lower"])<=down.divide(lo,Decimal(2*int(n)))
                assert Decimal.from_float(b["lottery_regret_gap_lower"])<=down.divide(lo,Decimal(4*int(n)))
            got[label]={"pairs":len(pairs),"mass_margin_decimal":[str(lo),str(hi)],"trial":best["trial"]}
        answer["directions"][direction]={"unique_proposals":len(checked),"passing":len(successes),"verified_best":got}
    return answer


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("--records",type=Path,default=HERE/"records")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    result={f:verify(f,args.work,args.records) for f in ("smol135","qwen05")}
    raw=(json.dumps(result,indent=2,sort_keys=True)+"\n").encode()
    if args.out:
        if args.out.exists():
            assert args.out.read_bytes()==raw
        else:
            args.out.write_bytes(raw)
    print(raw.decode())
