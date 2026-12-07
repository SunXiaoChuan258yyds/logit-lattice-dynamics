"""Convert genuine b13032 cache to prefixes and certify a pair from a disclosed file."""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path
import numpy as np
from native_intervals import HEADER, PREFIX_MAGIC, WIDTHS, candidate_contrast, weights, bound, prefix


def layout(stream):
    lead=stream.read(4)
    if lead==PREFIX_MAGIC:
        tag=stream.read(1)
        if len(tag)!=1 or tag[0] not in WIDTHS[:-1]: raise ValueError('Unknown high-bit file')
        bits=tag[0]
    else:
        stream.seek(0); bits=16
    head=stream.read(HEADER.size)
    magic,c,v,n=HEADER.unpack(head)
    if magic!=b'_logits_' or not 2<=c<=2**24 or not 2<=v<=2**24 or not 1<=n<=2**24:
        raise ValueError('Unsupported native header')
    row_size=(8+2*(v+v%2)) if bits==16 else (8+(v*bits+7)//8)
    rows=n*(c-1-c//2)
    start=stream.tell()+4*c*n
    if not rows or stream.seek(0,2)!=start+rows*row_size: raise ValueError('Incorrect file size')
    stream.seek(start)
    return bits,v,rows,row_size,start


def convert(src,dst,bits):
    if bits not in WIDTHS[:-1] or src.resolve()==dst.resolve(): raise ValueError('Invalid destination or width')
    with src.open('rb') as inp:
        old,v,rows,stride,start=layout(inp)
        if old!=16: raise ValueError('Pass an original b13032 file')
        with dst.open('xb') as out:
            inp.seek(0)
            out.write(PREFIX_MAGIC+bytes([bits]))
            remaining=start
            while remaining:
                part=inp.read(min(1<<20,remaining))
                out.write(part);remaining-=len(part)
            for _ in range(rows): out.write(prefix(inp.read(stride),v,bits))


def classify(src,afile,bfile):
    a=np.load(afile,mmap_mode='r',allow_pickle=False)
    b=np.load(bfile,mmap_mode='r',allow_pickle=False)
    with src.open('rb') as f:
        bits,v,rows,stride,start=layout(f)
        if a.shape!=(rows,v) or a.shape!=b.shape: raise ValueError('Candidate shapes must match native row order and vocabulary')
        intervals=[]
        for i in range(rows):
            raw=f.read(stride)
            d,offset=candidate_contrast(a[i],b[i])
            s=struct.unpack_from('<f',raw)[0]
            if not 2**-30<=s<=32/65535 or not math.isfinite(s):
                if not math.isfinite(s) or s<0: raise ValueError('Invalid native scale')
                # Convex combination of candidate coefficients needs only total mass 1.
                lo=math.nextafter(float(np.min(d))+offset[0],-math.inf)
                hi=math.nextafter(float(np.max(d))+offset[1],math.inf)
            else:
                lo,hi=bound(d,offset,*weights(raw,v,bits))
            intervals.append((lo,hi))
    end=[]
    for j,toward in [(0,-math.inf),(1,math.inf)]:
        s=math.nextafter(math.fsum(x[j] for x in intervals),toward)
        end.append(math.nextafter(s/rows,toward))
    return dict(bits=bits,vocab=v,rows=rows,file_bytes=src.stat().st_size,lower=end[0],upper=end[1],
                winner='A' if end[1]<0 else 'B' if end[0]>0 else 'unresolved')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest='action',required=True)
    setp=s.add_parser('pack')
    setp.add_argument('file',type=Path);setp.add_argument('output',type=Path);setp.add_argument('bits',type=int,choices=WIDTHS[:-1])
    read=s.add_parser('compare')
    read.add_argument('file',type=Path)
    read.add_argument('candidate_a',type=Path);read.add_argument('candidate_b',type=Path)
    args=p.parse_args()
    if args.action=='pack': convert(args.file,args.output,args.bits)
    else: print(json.dumps(classify(args.file,args.candidate_a,args.candidate_b),indent=2))
