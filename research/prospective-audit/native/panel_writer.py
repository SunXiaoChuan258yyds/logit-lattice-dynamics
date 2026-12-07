"""Teacher-side producer for registered nonconsecutive positions, separate from ranking."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tempfile
import time
import numpy as np

from native_intervals import WIDTHS,encode_source_row
from panel_io import WIRE,UNIT_BITS,digest,same_json,peak_bytes
from progressive import pack_part


def write(meta_path,teacher_path,vocab,out):
    start=time.perf_counter()
    raw=meta_path.read_bytes();meta=json.loads(raw)
    shape=len(meta['rows']),int(meta['valid'])
    if not 2<=vocab<=shape[1]:raise ValueError('Invalid requested vocabulary')
    src=np.load(teacher_path,mmap_mode='r',allow_pickle=False)
    if src.shape!=shape or src.dtype.str!='<f4':raise ValueError('Native FP32 matrix differs from metadata')
    out.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(raw).digest()
    cells=defaultdict(list)
    for i,r in enumerate(meta['rows']):cells[r['corpus']].append(i)
    report={'format':'row payloads follow b13032. Nonconsecutive positions use a distinct 44-byte panel header.',
            'family':meta['family'],'vocab':vocab,'meta_sha256':key.hex(),
            'teacher_sha256':digest(teacher_path),'metadata_bytes':len(raw),'cells':{}}
    with tempfile.TemporaryDirectory(prefix='writer-',dir=out) as tmp:
        temp=Path(tmp)
        for k,(name,indices) in enumerate(sorted(cells.items())):
            n=len(indices)
            rawname=f'cell-{k}.u16';planename=f'cell-{k}.rbp'
            ref=temp/rawname; planes=temp/planename
            with ref.open('wb') as f:
                f.write(WIRE.pack(b'R16A',n,vocab,key))
                for i in indices:f.write(encode_source_row(src[i,:vocab]))
            stride=8+2*(vocab+vocab%2)
            words=np.memmap(ref,dtype='u1',mode='r',offset=WIRE.size,shape=(n,stride))
            sizes={};hashes={};row_hashes=[hashlib.sha256(row).hexdigest() for row in words]
            acc=hashlib.sha256()
            with planes.open('wb') as f:
                def emit(x):f.write(x);acc.update(x)
                emit(WIRE.pack(b'RBP1',n,vocab,key))
                emit(words[:,:8].tobytes())
                for bits,step in zip(WIDTHS,UNIT_BITS):
                    for row in words:
                        code=np.frombuffer(row,'<u2',count=vocab,offset=8)
                        emit(pack_part((code>>(16-bits))&((1<<step)-1),step))
                    sizes[str(bits)]=f.tell();hashes[str(bits)]=acc.hexdigest()
                if vocab%2:emit(words[:,-2:].tobytes())
            # Close the last exported buffer before the temporary file is moved on Windows.
            del code,row,words
            for f in [ref,planes]:
                dest=out/f.name
                if dest.exists():
                    if digest(dest)!=digest(f):raise FileExistsError('Mismatching packet '+str(dest))
                else:f.replace(dest)
            report['cells'][name]={'index':k,'absolute_rows':indices,'native_file':rawname,
                   'progressive_file':planename,'native_sha256':digest(out/rawname),
                   'progressive_sha256':digest(out/planename),'prefix_sha256':hashes,'prefix_bytes':sizes,'row_sha256':row_hashes,
                   'native_bytes':(out/rawname).stat().st_size,'progressive_bytes':(out/planename).stat().st_size,
                   'header_bytes':WIRE.size,'row_header_bytes':8*n,'native_pad_bytes':2*n*(vocab%2)}
    same_json(out/'packet-manifest.json',report)
    (out/'writer-runtime.json').write_text(json.dumps({'seconds':time.perf_counter()-start,'peak_process_bytes':peak_bytes()}))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['meta','teacher','output']:p.add_argument('--'+n,required=True,type=Path)
    p.add_argument('--vocab',required=True,type=int)
    a=p.parse_args();write(a.meta,a.teacher,a.vocab,a.output)
