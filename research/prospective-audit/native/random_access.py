"""Measure byte ranges for matching selected-row reads from native and progressive packets."""
import json
import struct
from pathlib import Path
import numpy as np
from native_intervals import HERE,WIDTHS,HEADER
from progressive import MAGIC,STAGES,unpack_part


def selected(path,which,bits):
    ranges=[]
    with path.open('rb') as f:
        def take(offset,size):
            f.seek(offset); data=f.read(size)
            if len(data)!=size: raise ValueError('Short range')
            if ranges and ranges[-1][0]+ranges[-1][1]==offset:
                ranges[-1][1]+=size
            else:ranges.append([offset,size])
            return data
        progressive=path.suffix=='.lpb'
        shift=4 if progressive else 0
        if progressive and take(0,4)!=MAGIC: raise ValueError('Bad format')
        magic,c,v,n=HEADER.unpack(take(shift,HEADER.size))
        if magic!=b'_logits_':raise ValueError('Bad native magic')
        _tokens=take(shift+HEADER.size,c*n*4)
        start=shift+HEADER.size+c*n*4;rows=n*(c-1-c//2)
        if not 0<=which<rows: raise ValueError('No such row')
        if progressive:
            head=take(start+8*which,8);offset=start+8*rows
            codes=np.zeros(v,dtype=np.uint16)
            for depth,step in zip(WIDTHS,STAGES):
                stride=(v*step+7)//8
                codes=(codes<<step)|unpack_part(take(offset+which*stride,stride),step,v)
                offset+=rows*stride
                if depth==bits:break
        else:
            if bits!=16:raise ValueError('Native uint16 codes interleave their two bytes')
            stride=8+2*(v+v%2)
            row=take(start+which*stride,8+2*v)
            head=row[:8]; codes=np.frombuffer(row,'<u2',offset=8)
    return head,codes,ranges


def main(root, output):
    cases=json.loads((root/'receipts.json').read_bytes()); out={}
    for r in cases:
        folder=root/r['doc']
        h,ref,ranges=selected(folder/'reference.cache',7,16)
        rec={'native':ranges}
        for n in WIDTHS:
            head,codes,seeks=selected(folder/'reference.lpb',7,n)
            assert head==h and np.array_equal(codes,ref>>(16-n))
            rec[str(n)]=seeks
        out[r['doc']]=rec
    summary={n:{'bytes':sum(sum(size for _,size in x[n]) for x in out.values()),
                'ranges':sum(len(x[n]) for x in out.values())} for n in ['native',*map(str,WIDTHS)]}
    output.write_text(json.dumps({'documents':len(cases),'summary':summary,
        'first_document_ranges':list(out.values())[0]},indent=2));print(summary)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--legacy-cache-directory',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();main(args.legacy_cache_directory,args.output)
