"""Packet-only prospective rank and matched-byte controls. No teacher input or discovery."""
import argparse
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re
import struct
import time
import numpy as np
from native_intervals import WIDTHS,bound,weight_table
from market_score import certified_softmax
from panel_io import WIRE,UNIT_BITS,digest,lower_mean,same_json,peak_bytes
from progressive import unpack_part

GAMMA=1e-4


def load_public(meta_path,folder,packets):
    meta=json.loads(meta_path.read_bytes())
    manifest=json.loads((packets/'packet-manifest.json').read_bytes())
    if digest(meta_path)!=manifest['meta_sha256'] or meta['family']!=manifest['family']:
        raise ValueError('Metadata does not match packet')
    names=sorted(meta['names']); arrays={};hashes={}
    if not names or len(set(x.casefold() for x in names))!=len(names):raise ValueError('Nonunique candidates')
    for n in names:
        if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9._-]*',n) or n.casefold()=='teacher':raise ValueError('Invalid candidate ID')
        p=folder/(n+'.npy')
        if p.resolve().parent!=folder.resolve() or p.is_symlink():raise ValueError('Nonlocal candidate')
        z=np.load(p,mmap_mode='r',allow_pickle=False)
        if z.shape!=(len(meta['rows']),meta['valid']) or z.dtype.str!='<f4':raise ValueError('Unaligned candidate')
        arrays[n]=z[:,:manifest['vocab']];hashes[n]=digest(p)
    return meta,manifest,arrays,hashes


def prefix_rows(path,cell,vocab,bits,key):
    allowed=cell['prefix_bytes'][str(bits)]
    with path.open('rb') as f:raw=f.read(allowed)
    if len(raw)!=allowed or hashlib.sha256(raw).hexdigest()!=cell['prefix_sha256'][str(bits)]:
        raise ValueError('Truncated or incorrect public prefix')
    ids=cell['absolute_rows'];n=len(ids)
    if WIRE.unpack_from(raw)!=(b'RBP1',n,vocab,bytes.fromhex(key)):raise ValueError('Wrong panel header')
    headers=raw[WIRE.size:WIRE.size+8*n];pos=WIRE.size+8*n
    codes=np.zeros((n,vocab),dtype='<u2')
    for stage,step in zip(WIDTHS,UNIT_BITS):
        size=(vocab*step+7)//8
        for i in range(n):
            codes[i]=(codes[i]<<step)|unpack_part(raw[pos:pos+size],step,vocab)
            pos+=size
        if stage==bits:break
    if pos!=len(raw):raise AssertionError('Wrong cumulative bit count')
    return {i:(struct.unpack_from('<ff',headers,8*j),codes[j]) for j,i in enumerate(ids)},pos


def selected_native(path,cell,meta,vocab,cap,key,corpus):
    ids=cell['absolute_rows'];items={}
    for j,i in enumerate(ids):items.setdefault(meta['rows'][i]['id'],[]).append((i,j))
    ranked=sorted(items,key=lambda d:(hashlib.sha256(('native-byte-v1|'+meta['family']+'|'+corpus+'|'+d).encode()).digest(),d))
    stride=8+2*(vocab+vocab%2);used=WIRE.size;selected={};docs=[];reads=1
    with path.open('rb') as f:
        if WIRE.unpack(f.read(WIRE.size))!=(b'R16A',len(ids),vocab,bytes.fromhex(key)):raise ValueError('Bad raw packet')
        for doc in ranked:
            rows=items[doc]
            if used+stride*len(rows)>cap:break
            docs.append(doc)
            for i,j in rows:
                f.seek(WIRE.size+j*stride);raw=f.read(stride)
                if len(raw)!=stride or hashlib.sha256(raw).hexdigest()!=cell['row_sha256'][j]:raise ValueError('Truncated or corrupt raw row')
                used+=len(raw);reads+=1
                selected[i]=(struct.unpack_from('<ff',raw),np.frombuffer(raw,'<u2',count=vocab,offset=8))
    return selected,used,docs,reads


def raw_consumer(z,header,code):
    # Stock b13032 operations, portable NumPy expf/reductions. Does not invoke its CLI.
    scale,minimum=map(np.float32,header)
    lp=code.astype('f4')*scale+minimum
    keep=lp>np.float32(-16);h=lp[keep]
    m=z.max();part=np.float32(np.log(np.exp(z-m).sum(dtype=float)))
    return float(np.sum(np.exp(h)*((h-z[keep])+(m+part)),dtype=float))


def summarize(meta,arrays,cell,seen,bits,stock):
    names=sorted(arrays);pairs=list(combinations(names,2));v=next(iter(arrays.values())).shape[1]
    raw_scores={n:[] for n in names};center_scores={n:[] for n in names}
    vals={p:[] for p in pairs}
    for i in cell['absolute_rows']:
        zs={n:arrays[n][i] for n in names}
        if any(not np.isfinite(z).all() or np.max(np.abs(z))>4096 for z in zs.values()):
            raise ValueError('Unsupported candidate values')
        zn={n:certified_softmax(z)[2] for n,z in zs.items()};ds={n:z.astype(float) for n,z in zs.items()}
        lo=hi=None
        if i in seen:
            header,codes=seen[i];s=header[0]
            if not math.isfinite(s) or s<0:raise ValueError('Bad stored scale')
            if 2**-30<=s<=32/65535:
                l,h=weight_table(s,bits);lo,hi=l[codes],h[codes]
                mid=lo+hi;mid/=mid.sum()
            else:mid=np.full(v,1./v)
            for n,z in zs.items():
                center_scores[n].append(sum(zn[n])*.5-float(np.sum(mid*ds[n])))
                if stock:raw_scores[n].append(raw_consumer(z,header,codes))
        for a,b in pairs:
            d=ds[b]-ds[a]
            off=(zn[a][0]-zn[b][1]-2**-36,zn[a][1]-zn[b][0]+2**-36)
            limits=(math.nextafter(float(np.min(d))+off[0],-math.inf),math.nextafter(float(np.max(d))+off[1],math.inf)) if lo is None else bound(d,off,lo,hi)
            vals[a,b].append(limits)
    upper={a:{a:0.} for a in names};mids={n:[] for n in names}; bounds={}
    for (a,b),vlist in vals.items():
        lo=lower_mean([x[0] for x in vlist],False);hi=lower_mean([x[1] for x in vlist],True)
        upper[a][b]=hi;upper[b][a]=-lo;mids[a].append(.5*(lo+hi));mids[b].append(-.5*(lo+hi))
        bounds[a+'/'+b]=[lo,hi]
    regret={n:max(x.values()) for n,x in upper.items()}
    mean=lambda x:{n:math.fsum(v)/len(v) for n,v in x.items()} if all(x.values()) else {}
    center=mean(center_scores);public=mean(raw_scores);midpoint=mean(mids)
    pick=lambda sc:min(sc,key=lambda n:(sc[n],n)) if sc else None
    return {'pair_intervals':bounds,'upper_regret':regret,'tolerance':GAMMA,
            'certified_gamma_actions':[n for n in names if regret[n]<=GAMMA],
            'certified_strict_winners':[n for n in names if all(upper[n][j]<0 for j in names if j!=n)],
            'strict_decided_pairs':sum(h<0 or l>0 for l,h in bounds.values()),
            'bin_center_cross_entropy':center,'bin_center_choice':pick(center),
            'projected_interval_midpoint':midpoint,'interval_midpoint_choice':pick(midpoint),
            'b13032_truncated_point_kl':public,'b13032_point_choice':pick(public)}


def run(meta_path,candidate_dir,packets,out,mode,bits):
    start=time.perf_counter()
    meta,m,arr,hashes=load_public(meta_path,candidate_dir,packets)
    result={'family':meta['family'],'vocab':m['vocab'],'mode':mode,'budget_bits':bits,'candidate_sha256':hashes,
            'meta_sha256':m['meta_sha256'],'common_metadata_bytes':meta_path.stat().st_size,
            'manifest_bytes':(packets/'packet-manifest.json').stat().st_size,'cells':{}}
    for name,cell in sorted(m['cells'].items()):
        indices=cell['absolute_rows']
        if indices!=[i for i,r in enumerate(meta['rows']) if r['corpus']==name]:raise ValueError('Mismatched row selection')
        cap=cell['prefix_bytes'][str(bits)]
        if mode=='prefix':
            rows,used=prefix_rows(packets/cell['progressive_file'],cell,m['vocab'],bits,m['meta_sha256'])
            nbits=bits;extra={'logical_ranges':1}
        else:
            cap=cell['native_bytes'] if mode=='native16' else cap
            rows,used,docs,reads=selected_native(packets/cell['native_file'],cell,meta,m['vocab'],cap,m['meta_sha256'],name)
            nbits=16;extra={'read_documents':docs,'logical_row_reads_plus_header':reads}
            if mode=='native16' and len(rows)!=len(indices):raise AssertionError('Incomplete native baseline')
        res=summarize(meta,arr,cell,rows,nbits,stock=nbits==16)
        result['cells'][name]={'bytes_read':used,'byte_cap':cap,'all_rows':len(indices),'opened_rows':len(rows),
                               'candidate_rows_evaluated':len(indices)*len(arr),'native_full_bytes':cell['native_bytes'],**extra,**res}
    out.mkdir(parents=True,exist_ok=True)
    target=out/(mode+'-'+str(bits)+'.json')
    same_json(target,result)
    (out/(mode+'-'+str(bits)+'-runtime.json')).write_text(json.dumps({'seconds':time.perf_counter()-start,'peak_process_bytes':peak_bytes()}))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['meta','candidates','packets','output']:p.add_argument('--'+n,required=True,type=Path)
    p.add_argument('--bits',type=int,choices=WIDTHS,required=True)
    p.add_argument('--mode',choices=['prefix','matched-rows','native16'],default='prefix')
    a=p.parse_args()
    if a.mode=='native16' and a.bits!=16:p.error('native16 requires --bits 16')
    run(a.meta,a.candidates,a.packets,a.output,a.mode,a.bits)
