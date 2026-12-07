"""Synthetic end-to-end test, including a physically truncated prefix and unread rows."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from panel_writer import write
from panel_reader import run
from native_intervals import WIDTHS


def main():
    with TemporaryDirectory() as path:
        root=Path(path);writer=root/'private';reader=root/'public'
        writer.mkdir();reader.mkdir()
        rows=[dict(corpus=corpus,id=f'{doc:02}',position=t) for corpus in ['A','B'] for doc in range(3) for t in (64,80,96,112)]
        meta=dict(family='synthetic',valid=65,rows=rows,names=['a','b','c'])
        meta_path=reader/'meta.json';meta_path.write_text(json.dumps(meta))
        rng=np.random.default_rng(47);teacher=rng.normal(0,5,(len(rows),65)).astype('<f4')
        teacher[0]=1.;np.save(writer/'only-teacher.npy',teacher)
        cand={n:(teacher+rng.normal(0,std,teacher.shape)).astype('<f4') for n,std in zip(meta['names'],[.01,.7,2.])}
        for n,z in cand.items():np.save(reader/(n+'.npy'),z)
        for v in [65,64]:
            packets=root/f'packets-{v}';out=root/f'results-{v}'
            m=write(meta_path,writer/'only-teacher.npy',v,packets)
            def logp(z):
                z=z[:,:v].astype(float);z=z-z.max(1,keepdims=True)
                return z-np.log(np.exp(z).sum(1,keepdims=True))
            p=np.exp(logp(teacher));target={n:-np.sum(p*logp(z),axis=1) for n,z in cand.items()}
            for bits in WIDTHS:
                for mode in ['prefix','matched-rows']+(['native16'] if bits==16 else []):
                    result=run(meta_path,reader,packets,out,mode,bits)
                    for name,cell in result['cells'].items():
                        idx=m['cells'][name]['absolute_rows']
                        assert cell['bytes_read']<=cell['byte_cap']
                        for pair,(lo,hi) in cell['pair_intervals'].items():
                            a,b=pair.split('/');true=float((target[a][idx]-target[b][idx]).mean())
                            assert lo<=true<=hi,(mode,bits,pair,true,lo,hi)
            for cell in m['cells'].values():
                file=packets/cell['progressive_file']
                with file.open('r+b') as f:f.truncate(cell['prefix_bytes']['8'])
                (packets/cell['native_file']).unlink()
            # Reuses byte-identical evidence even when no further stage physically exists.
            run(meta_path,reader,packets,out,'prefix',8)
    print('Passed odd/even vocab, constant and clipped rows, all stages, all pairs, both cells, matched whole-document reads and physically truncated 8-bit input.')

if __name__=='__main__':main()
