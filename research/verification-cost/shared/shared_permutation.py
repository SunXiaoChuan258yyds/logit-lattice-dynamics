"""Test a fixed, shared output permutation on native FP32 measurements."""
import argparse
from collections import Counter
import hashlib
import os
import json
import math
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = next(x for x in [OUT, *OUT.parents, Path.cwd()] if (x/'experiments/market_score.py').is_file())
sys.path.insert(0, str(ROOT/'experiments'))
from market_capture import panel
from market_score import certificate_packet, certified_softmax, opened_bounds
from rank_native_gguf import digest_file

def load(name):
    if name == 'qwen':
        path = Path(os.environ.get('LOGIT_CAPTURE_BUILD',ROOT/'build'))/'q35-market'
        ordered = panel(path)
        record = json.loads((path/'teacher-receipt.json').read_bytes())
        checked = {(x['spec']['case'],x['spec']['stratum']):x for x in record['receipts']}
        source = []
        cases = []
        for case, _, positions in ordered:
            for j, pos in enumerate(positions):
                x=checked[case,j]
                f=path/x['spec']['npy']
                assert x['spec']['position']==pos and digest_file(f)==x['npy_sha256']
                source.append(np.load(f)[:248070])
                cases.append(case)
        cand=[]
        for n in ['artemis','unsloth']:
            f=path/(n+'.npy')
            assert digest_file(f)==json.loads((path/(n+'-run.json')).read_bytes())['sha256']
            cand.append(np.load(f, mmap_mode='r')[:,:248070])
        return np.stack(source), *cand, np.array(cases)
    folder=Path(os.environ.get('LOGIT_SHARED_INPUTS',OUT/'inputs'))
    files=[folder/('wiki-'+n+'.npy') for n in ['teacher','layer26','layer08']]
    z,a,b=[np.load(f,mmap_mode='r') for f in files]
    meta=json.loads((ROOT/'results/layer-selection/manifest.json').read_bytes())['variants']
    assert all(hashlib.sha256(memoryview(mat).cast('B')).hexdigest()==meta[n]['native_sha256'] for n,mat in zip(['teacher','layer26','layer08'],[z,a,b]))
    return z,a,b,np.array([r['doc'] for r in json.loads((ROOT/'results/layer-selection/panel.json').read_bytes())])

def partition(z, ids, rows):
    if not len(rows):
        return [ids]
    signatures=np.ascontiguousarray(z[rows][:,ids].T).view(np.dtype((np.void,4*len(rows)))).ravel()
    ix=np.argsort(signatures,kind='stable')
    ordered=signatures[ix]
    cuts=np.r_[0,np.flatnonzero(ordered[1:] != ordered[:-1])+1,len(ix)]
    return [ids[ix[i:j]] for i,j in zip(cuts[:-1],cuts[1:]) if j-i>1]

def search(p,d,groups):
    # columns in p are source token IDs and columns in d are destination IDs.
    n,v=p.shape
    assigned=np.arange(v,dtype=np.int32)
    rng=np.random.default_rng(1207121)
    def swap_positions(left,right):
        for start in range(0,len(left),2048):
            x,y = left[start:start+2048],right[start:start+2048]
            # FP32 proposals use a final independently enclosed FP64 evaluation.
            gain=np.sum((p[:,assigned[x]]-p[:,assigned[y]])*(d[:,y]-d[:,x]),axis=0,dtype=np.float64)
            x,y=x[gain>0],y[gain>0]
            assigned[x],assigned[y]=assigned[y],assigned[x]
    for g in groups:
        for _ in range(32):
            s=rng.permutation(g)
            k=len(s)//2
            swap_positions(s[:k],s[k:2*k])
    if groups:
        eligible=np.concatenate(groups)
        mass=p[:,eligible].sum(axis=1,dtype=np.float64)
        for row in np.argsort(-mass,kind='stable')[:32]:
            for g in groups:
                order=np.argsort(p[row,assigned[g]],kind='stable')
                ideal=np.argsort(d[row,g],kind='stable')
                discord=np.argsort(order,kind='stable')-np.argsort(ideal,kind='stable')
                priority=g[np.argsort(discord,kind='stable')]
                k=len(g)//2
                swap_positions(priority[:k],priority[::-1][:k])
    return assigned

def cycle_stats(perm):
    seen=np.zeros(len(perm),bool)
    counts=Counter()
    for i in np.flatnonzero(perm!=np.arange(len(perm))):
        if seen[i]: continue
        j=i
        steps=0
        while not seen[j]:
            seen[j]=True
            j=perm[j]
            steps+=1
        counts[steps]+=1
    return dict(moved=int(seen.sum()),rank_I_minus_P=int(seen.sum()-sum(counts.values())),
                nontrivial_cycles=sum(counts.values()),longest=max(counts,default=0))

def run(name):
    z,a,b,cases=load(name)
    n,v=z.shape
    assert z.dtype==np.float32 and a.dtype==np.float32 and b.dtype==np.float32
    scale=1<<40
    identity=np.arange(v)
    cutoff=np.partition(z,-512,axis=1)[:,-512]
    ids=np.flatnonzero((z<cutoff[:,None]).all(axis=0))
    d=np.empty((n,v),np.float32)
    p=np.empty_like(d)
    normalizers=[]
    native_packets=[]
    base=[]
    fp=OUT/(name+'-baseline.json')
    for i in range(n):
        aa=a[i].astype(float); bb=b[i].astype(float)
        t=certified_softmax(z[i])
        za,zb=certified_softmax(aa)[2],certified_softmax(bb)[2]
        normalizers.append((za,zb))
        native_packets.append(certificate_packet(z[i],512,t).tobytes())
        base.append(opened_bounds(t,aa,bb,za,zb))
        d[i]=bb-aa
        p[i]=t[0]
    if name=='qwen':
        assert b''.join(native_packets)==(ROOT/'results/market/head512.bin').read_bytes()
    def summarize(bounds):
        # one extra outward tick per averaged bound covers division as well
        lo=sum(math.floor(x[0]*scale) for x in bounds)
        hi=sum(math.ceil(x[1]*scale) for x in bounds)
        return {'ticks':[lo,hi], 'denominator':n*scale,
                'nat':[math.nextafter(lo/(n*scale),-math.inf),math.nextafter(hi/(n*scale),math.inf)]}
    origin=summarize(base)
    fp.write_text(json.dumps(dict(panel=name,shape=[n,v],eligible=len(ids),identity=origin),indent=2),'utf8')
    print('prepared',name,n,v,len(ids),origin['nat'],flush=True)
    def evaluate(groups,perm,rows,apply_packets=True):
        # Blockwise sorted source probabilities maximize the sum with sorted contrast.
        # Singleton terms stay fixed. Use the actual permuted FP32 logits, then
        # enclose the *entire* contrast with the same verified routine as an opened row.
        relaxed=[]
        attained=[]
        alternative=[]
        if np.array_equal(perm,identity):
            attained=base
        for i in range(n):
            if not groups:
                relaxed=base
                break
            aa=a[i].astype(float); bb=b[i].astype(float)
            dd=bb-aa
            za,zb=normalizers[i]
            rz=z[i].copy()
            for g in groups:
                order=g[np.argsort(dd[g],kind='stable')]
                rz[order]=np.sort(z[i,g],kind='stable')
            relaxed.append(opened_bounds(certified_softmax(rz),aa,bb,za,zb))
            if not np.array_equal(perm,identity):
                alt=z[i,perm]
                if i in rows: assert alt.tobytes()==z[i].tobytes()
                tm=certified_softmax(alt)
                attained.append(opened_bounds(tm,aa,bb,za,zb))
                if apply_packets:
                    ap=certificate_packet(alt,512,tm).tobytes()
                    assert ap==native_packets[i]
                    alternative.append(ap)
        if not groups:
            attained=base
        assert sum(x[0] for x in attained) <= sum(x[1] for x in relaxed)
        return summarize(attained),summarize(relaxed)
    groups=[ids]
    perm=search(p,d,groups)
    np.save(OUT/(name+'-permutation.npy'),perm,allow_pickle=False)
    got,upper=evaluate(groups,perm,set())
    head_digest=hashlib.sha256(b''.join(native_packets)).hexdigest()
    result=dict(panel=name,rows=n,vocabulary=v,eligible=len(ids),certificate_packets_compared=n,
                reference_packet_sha256=head_digest,identity=origin,zero_open=dict(attained=got,relaxed=upper,**cycle_stats(perm)),opened={})
    out=OUT/(name+'-result.json')
    out.write_text(json.dumps(result,indent=2),'utf8')
    print('zero',name,result['zero_open'],flush=True)
    items=[(c,[c]) for c in sorted(set(cases))]
    if name=='qwen':
        published=json.loads((ROOT/'results/market/packet-only.json').read_bytes())['greedy_order'][:2]
        items.append(('+'.join(published),published))
    for label,cs in items:
        rows=np.flatnonzero(np.isin(cases,cs))
        groups=partition(z,ids,rows)
        active=[g for g in groups if np.any(z[:,g].view(np.uint32)!=z[:,g[:1]].view(np.uint32))]
        perm=search(p,d,active) if active else identity
        got,upper=evaluate(active,perm,set(rows))
        result['opened'][label]=dict(eligible_moving=sum(map(len,groups)),nonsingleton_classes=len(groups),
                                     max_class=max(map(len,groups),default=1),attained=got,relaxed=upper,**cycle_stats(perm))
        if np.any(perm!=identity):
            np.savez_compressed(OUT/(name+'-opened-'+str(len(result['opened']))+'.npz'),moved=np.flatnonzero(perm!=identity),
                                source=perm[perm!=identity],rows=rows)
        out.write_text(json.dumps(result,indent=2),'utf8')
    print('done',name,len(items),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('panel',choices=['qwen','smol'])
    run(parser.parse_args().panel)
