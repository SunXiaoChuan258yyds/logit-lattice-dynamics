"""Stream one progressive file up to 4, 6, 8, 12 or 16 bits. Full decode restores native cache."""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path
import numpy as np
from native_intervals import HEADER, WIDTHS, candidate_contrast, weights, bound, weight_table
from certify_native import layout
from panel_io import lower_mean

MAGIC=b'LPB1'
STAGES=(4,2,2,4,4)


def pack_part(code,bits):
    per=8//bits
    u=np.pad(code.astype('u1'),(0,(-len(code))%per)).reshape(-1,per)
    out=np.zeros(len(u),'u1')
    for j in range(per): out=(out<<bits)|u[:,j]
    return out.tobytes()


def unpack_part(raw,bits,v):
    u=np.frombuffer(raw,'u1')
    return np.column_stack([(u>>(j*bits))&((1<<bits)-1) for j in reversed(range(8//bits))]).ravel()[:v]


def convert(src,dst):
    if dst.resolve()==src.resolve(): raise ValueError('Distinct destination required')
    with src.open('rb') as fin, dst.open('xb') as out:
        width,v,n,stride,start=layout(fin)
        if width!=16: raise ValueError('Original native cache required')
        fin.seek(0); out.write(MAGIC);out.write(fin.read(start))
        for i in range(n):
            fin.seek(start+i*stride);out.write(fin.read(8))
        for b,step in zip(WIDTHS,STAGES):
            for i in range(n):
                fin.seek(start+i*stride+8)
                code=np.frombuffer(fin.read(2*v),'<u2')
                out.write(pack_part((code>>(16-b))&((1<<step)-1),step))
        if v%2:
            for i in range(n):
                fin.seek(start+(i+1)*stride-2);out.write(fin.read(2))


def read_width(src,bits):
    if bits not in WIDTHS: raise ValueError('Unsupported bit budget')
    with src.open('rb') as f:
        if f.read(4)!=MAGIC: raise ValueError('Wrong progressive header')
        fixed=f.read(HEADER.size)
        magic,c,v,chunks=HEADER.unpack(fixed)
        if magic!=b'_logits_' or not 2<=c<=2**24 or not 2<=v<=2**24 or chunks<1: raise ValueError('Wrong native header')
        tokens=f.read(4*c*chunks)
        n=(c-1-c//2)*chunks
        if len(tokens)!=4*c*chunks or n<=0: raise ValueError('Truncated native context')
        headers=f.read(8*n)
        if len(headers)!=8*n: raise ValueError('Truncated row headers')
        codes=np.zeros((n,v),dtype='<u2')
        for b,step in zip(WIDTHS,STAGES):
            for i in range(n):
                m=(v*step+7)//8
                part=f.read(m)
                if len(part)!=m: raise ValueError('Truncated permitted bits')
                codes[i]=(codes[i]<<step)|unpack_part(part,step,v)
            if b==bits: break
        used=f.tell()
    return fixed+tokens,headers,codes,used


def restore(src,dst):
    original,headers,words,used=read_width(src,16)
    n,v=words.shape
    with src.open('rb') as inp,dst.open('xb') as out:
        inp.seek(used)
        padding=inp.read()
        if len(padding)!=2*n*(v%2): raise ValueError('Invalid final padding')
        out.write(original)
        for i in range(n):
            out.write(headers[i*8:(i+1)*8]);out.write(words[i].tobytes())
            if v%2:out.write(padding[i*2:i*2+2])


def score(src,bits,a,b,indices=None):
    _,head,codes,used=read_width(src,bits)
    n,v=codes.shape
    if indices is None: indices=list(range(n))
    if len(indices)!=len(set(indices)) or not indices or any(i<0 or i>=n for i in indices):
        raise ValueError('Invalid position subset')
    if a.shape!=b.shape or a.shape!=(len(indices),v): raise ValueError('Align and validate token/position provenance before scoring')
    vals=[]
    for k,i in enumerate(indices):
        scale=struct.unpack_from('<f',head,8*i)[0]
        d,offset=candidate_contrast(a[k],b[k])
        if not math.isfinite(scale) or scale<0: raise ValueError('Nonfinite or negative scale')
        if not 2**-30<=scale<=32/65535:
            limits=(math.nextafter(float(np.min(d))+offset[0],-math.inf),math.nextafter(float(np.max(d))+offset[1],math.inf))
        else:
            lo,hi=weight_table(scale,bits)
            limits=bound(d,offset,lo[codes[i]],hi[codes[i]])
        vals.append(limits)
    return {'read_bytes':used,'rows_scored':len(indices),'lower':lower_mean([x for x,_ in vals],False),
            'upper':lower_mean([y for _,y in vals],True)}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    command=parser.add_subparsers(dest='operation',required=True)
    for op in ['pack','restore']:
        x=command.add_parser(op);x.add_argument('input',type=Path);x.add_argument('output',type=Path)
    x=command.add_parser('compare');x.add_argument('input',type=Path);x.add_argument('bits',type=int,choices=WIDTHS)
    x.add_argument('a',type=Path);x.add_argument('b',type=Path)
    args=parser.parse_args()
    if args.operation=='pack':convert(args.input,args.output)
    elif args.operation=='restore':restore(args.input,args.output)
    else: print(json.dumps(score(args.input,args.bits,np.load(args.a,mmap_mode='r'),np.load(args.b,mmap_mode='r')),indent=2))
