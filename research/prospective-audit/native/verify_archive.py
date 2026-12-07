"""Replay all 59 official-cache comparisons from the separate, hash-pinned archive."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np

from native_intervals import HERE,WIDTHS,encode_source_row,read_native,candidate_contrast,bound,weights,prefix
from panel_io import digest,lower_mean
from progressive import convert,read_width,restore


def verify(archive):
    evidence=HERE/'evidence'
    manifest=json.loads((evidence/'archive-manifest.json').read_bytes())
    official=json.loads((evidence/'verified-progressive.json').read_bytes())
    if digest(archive)!=manifest['full_local_archive']['sha256']:raise ValueError('Archive hash mismatch')
    result={b:[] for b in WIDTHS};used={b:0 for b in WIDTHS}
    with ZipFile(archive) as z,TemporaryDirectory() as tmp:
        root=Path(tmp);src=root/'reference.cache';plane=root/'reference.lpb';back=root/'restored'
        for r in official['document_receipts']:
            base=r['doc']+'/'
            raw=z.read(base+'reference.cache');src.write_bytes(raw)
            if digest(src)!=r['native_sha256']:raise ValueError('Wrong native file')
            start,n,v,stride=read_native(raw);j=24-17
            t,a,b=[np.frombuffer(z.read(base+k+'.f32'),'<f4') for k in ['teacher','layer26','layer08']]
            if not all(s.shape==(v,) for s in [t,a,b]):raise ValueError('Wrong aligned FP32 row')
            original=raw[start+j*stride:start+(j+1)*stride]
            assert encode_source_row(t)==original
            convert(src,plane);restore(plane,back)
            if back.read_bytes()!=raw or digest(plane)!=r['progressive_sha256']:raise ValueError('Byte roundtrip mismatch')
            d,off=candidate_contrast(a,b)
            for bits in WIDTHS:
                _,_,codes,count=read_width(plane,bits)
                assert np.array_equal(codes[j],np.frombuffer(original,'<u2',count=v,offset=8)>>(16-bits))
                part=prefix(original,v,bits);l,u=weights(part,v,bits)
                lo,hi=bound(d,off,l,u)
                expected=r['results'][str(bits)]
                assert abs(lo-expected['lower'])<1e-12 and abs(hi-expected['upper'])<1e-12 and count==expected['read_bytes']
                result[bits].append((lo,hi));used[bits]+=count
            plane.unlink();back.unlink()
    out={b:{'read_bytes':used[b],'lower':lower_mean([l for l,_ in rows],False),'upper':lower_mean([h for _,h in rows],True)}
         for b,rows in result.items()}
    print(json.dumps(out,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path)
    verify(p.parse_args().archive)
