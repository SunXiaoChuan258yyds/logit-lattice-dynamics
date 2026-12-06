"""Independent, decoder-only replay of the saved 3076-byte references against native logits."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parents[1]
BYTES=3076


def candidates(mode):
    if mode=='qwen':
        base=BASE/'build/qwen-public-transfer/ranges'
        for case in range(10):
            for stratum in range(4):
                blocks=sorted(range(64),key=lambda b:hashlib.sha256(f'qwen-transfer-v1|{case}|{stratum}|{b}'.encode()).digest())[:2]
                for b in sorted(blocks):
                    q=[np.memmap(base/f'case{case}-stratum{stratum}-block{b}-{n}.f32',mode='r',dtype='<f4',shape=(8,248320)) for n in ['A','B']]
                    for s in range(8): yield np.stack([z[s,:248077] for z in q])
    else:
        base=BASE/'build'/('lfm-transfer-cpu' if mode=='lfm-cpu' else 'lfm-transfer')
        q=[np.load(base/f'upgrade-{n:02d}.npy',mmap_mode='r') for n in range(16)]
        for s in range(192): yield np.stack([z[s] for z in q])


def run(mode,stratified):
    folder=BASE/'results'/(('adaptive-head-strata-' if stratified else 'adaptive-head-')+mode)
    summary=json.loads((folder/'summary.json').read_text())
    bounds=list(csv.DictReader((folder/'pair-bounds.csv').open()))
    files={p.name.removesuffix('-seed0.bin'):p.read_bytes() for p in folder.glob('*-seed0.bin')}
    vars_=np.load(folder/'row-variances.npz')
    for key,data in files.items():
        assert hashlib.sha256(data).hexdigest()==summary['methods'][key]['witness_sha256']
        v=vars_[key]
        assert abs(np.sqrt(np.mean(v.sum(axis=0)))/len(v)-summary['methods'][key]['conditional_pair_rms'])<1e-15
    totals={}
    for seq,q in enumerate(candidates(mode)):
        c,V=q.shape
        z=q.astype(float)-q.max(axis=1)[:,None]
        lp=z-np.log(np.exp(z).sum(axis=1))[:,None]
        w=2 if V<65537 else 4;ut='<u2' if w==2 else '<u4'
        for name,data in files.items():
            rec=data[seq*BYTES:(seq+1)*BYTES];assert len(rec)==BYTES
            fixed=name in ['fixed16','head_tail']
            off=0 if fixed else 2
            k=256 if fixed else int.from_bytes(rec[:2],'little')
            s=4 if name in ['adaptive32','head_tail'] else 2
            hi=np.frombuffer(rec,dtype=ut,count=k,offset=off);off+=k*w
            h=np.frombuffer(rec,dtype='<f4' if s==4 else '<f2',count=k,offset=off).astype(float);off+=k*s
            if name=='head_tail':
                t=float(np.frombuffer(rec,dtype='<f4',count=1,offset=off)[0]);off+=4
            else:
                t=1-sum(h)
            count=(BYTES-off)//w
            i=np.frombuffer(rec,dtype=ut,count=count,offset=off)
            assert np.all(i<V) and np.all(hi<V) and len(set(hi))==k and t>=0
            totals[name]=totals.get(name,0.)-(lp[:,hi]@h+t*np.mean(lp[:,i],axis=1))
    n=seq+1; assert all(len(raw)==BYTES*n for raw in files.values())
    error=max(abs((totals[row['method']][int(row['a'])]-totals[row['method']][int(row['b'])])/n-float(row['seed0_gap'])) for row in bounds)
    assert error<2e-12
    print(mode,'strata' if stratified else 'iid',len(files),'witnesses',n,'rows',len(bounds),'pair checks; max error',error)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['lfm','lfm-cpu','qwen']);parser.add_argument('--stratified',action='store_true')
    args=parser.parse_args();run(args.mode,args.stratified)

