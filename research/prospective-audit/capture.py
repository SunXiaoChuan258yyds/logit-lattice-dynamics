"""Capture aligned CPU FP32 rows and encode the predeclared top-512 probability packet."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import numpy as np

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'experiments'))
from market_score import certificate_packet
from rank_native_api import Runtime, Model
from rank_native_gguf import digest_file

POSITIONS=(64,80,96,112)

def save(path,data):
    raw=(json.dumps(data,indent=2,ensure_ascii=False)+'\n').encode()
    if path.exists() and path.read_bytes()!=raw: raise ValueError('Refusing to overwrite a different record: '+path.name)
    path.write_bytes(raw)

def family_assets(assets,library,tag):
    frozen=next(f for f in json.loads(assets.read_bytes()) if f['base'].rsplit('/',1)[1]==tag)
    inputs=json.loads((library/(tag+'-weights.json')).read_bytes())
    allowed={c['sha256'] for c in frozen['candidates']}
    indexed={e['sha256']:e for e in inputs}
    if not allowed.issubset(indexed):raise ValueError('Candidate weight audit incomplete')
    groups={}
    for entry in sorted((indexed[h] for h in allowed),key=lambda e:e['repo'].casefold()):
        groups.setdefault(entry['tensor_sha256'],entry)
    if len(groups)<3:raise ValueError('Fewer than three distinct candidate weight sets')
    names={}
    for tensor,entry in sorted(groups.items()):
        publisher=entry['repo'].split('/')[0].lower()
        names[publisher+'-'+tensor[:8]]=entry['sha256']
    return names,frozen['reference']['sha256']

def selected(panel,model):
    rows=[];inputs=[]
    for corpus,source in sorted(panel.items()):
        group=[]
        for record in source['documents']:
            ids=model.tokens(record['text'])
            if len(ids)<128:continue
            prefix=ids[:128]
            public={k:v for k,v in record.items() if k!='text'}
            public['token_ids']=prefix
            group.append(public)
            if len(group)==24: break
        if len(group)!=min(24,source['eligible']):raise ValueError('Insufficient eligible text in '+corpus)
        for item in group:
            inputs.append(item)
            rows.extend(dict(corpus=corpus,id=item['id'],position=j) for j in POSITIONS)
    if len({(r['corpus'],r['id'],r['position']) for r in rows})!=len(rows):raise ValueError('Duplicate rows')
    return inputs,rows

def file_for(lib,h):
    f=lib/'weights'/(h+'.gguf')
    if not f.is_file() or digest_file(f)!=h:raise ValueError('Missing verified GGUF: '+h)
    return f

def materialize(args):
    folder=args.capture/args.family;folder.mkdir(exist_ok=True,parents=True)
    assets=Path(__file__).with_name('frozen-assets.json')
    names,teacher=family_assets(assets,args.library,args.family)
    runtime=Runtime(args.dll)
    panel=json.loads(args.documents.read_bytes())
    with_model=Model(runtime,file_for(args.library,teacher),threads=args.threads,context_size=128,embeddings=False)
    try:inputs,rows=selected(panel,with_model);width=with_model.v
    finally:with_model.close()
    meta=dict(family=args.family,names=sorted(names),valid=width,rows=rows,
              distinct_tensor_candidates=names,teacher_gguf_sha256=teacher,
              tokenizer_input_rows=len(inputs),runtime_sha256=digest_file(args.dll/'llama.dll'),
              threads=args.threads,backend='cpu',context=128,positions=list(POSITIONS))
    save(folder/'meta.json',meta)
    save(folder/'token-panel.json',inputs)
    captures={'teacher':teacher,**names}
    for name,h in captures.items():
        file=folder/(name+'.npy'); receipt=folder/(name+'-capture.json')
        weight=file_for(args.library,h)
        if file.is_file() and receipt.is_file():
            previous=json.loads(receipt.read_bytes())
            if previous['gguf']!=h or previous['array_sha256']!=digest_file(file):raise ValueError('Capture differs')
            continue
        clock=time.monotonic()
        model=Model(runtime,weight,threads=args.threads,context_size=128,embeddings=False)
        try:
            if model.v!=width:raise ValueError('Candidate vocabulary mismatch')
            partial=file.with_suffix('.partial.npy')
            out=np.lib.format.open_memmap(partial,mode='w+',dtype='<f4',shape=(len(rows),width))
            documents={a['id']:a['text'] for source in panel.values() for a in source['documents']}
            for i,item in enumerate(inputs):
                if model.tokens(documents[item['id']])[:128]!=item['token_ids']:raise ValueError('Candidate tokenizer mismatch')
                z,_=model.decode(item['token_ids'],[j+1 for j in POSITIONS])
                if not np.isfinite(z).all(): raise ValueError('Nonfinite model output')
                out[4*i:4*i+4]=z
            out.flush();del out
            partial.replace(file)
        finally:model.close()
        save(receipt,dict(gguf=h,array_sha256=digest_file(file),seconds=round(time.monotonic()-clock,4),
                          cpu=platform.processor(),source_rows_sha256=digest_file(folder/'token-panel.json')))
        print(args.family,name,'captured',len(rows),'rows',flush=True)
    # The writer alone sees the original teacher. It does not load any candidate.
    array=np.load(folder/'teacher.npy',mmap_mode='r',allow_pickle=False)
    tmp=folder/'head512.partial'
    with tmp.open('wb') as out:
        for logits in array:out.write(certificate_packet(logits,512).tobytes())
    tmp.replace(folder/'head512.bin')
    print(args.family,'packet',digest_file(folder/'head512.bin'),flush=True)

if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--library',type=Path,required=True)
    arg.add_argument('--documents',type=Path,required=True)
    arg.add_argument('--capture',type=Path,required=True)
    arg.add_argument('--family',required=True)
    arg.add_argument('--dll',type=Path,required=True)
    arg.add_argument('--threads',type=int,default=4)
    materialize(arg.parse_args())
