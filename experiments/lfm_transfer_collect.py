"""Collect the locked LFM2 matched-size upgrades, then score the archived native logits."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from lfm_transfer import CORPUS_REV, CORPUS_SHA, FORMATS, MODEL, POSITIONS, REV, SHA, VULKAN_DLLS
from lfm_transfer import quantize, select_gpu, sha_array, stream, validation_panel
from rank_hidden_control import write_csv
from rank_layer_collect import Scores
from rank_native_api import Model, Runtime
from rank_native_gguf import digest_file, inspect


LOCK='8645d84bf1f3281564c77d51f2c697c631ec11ce'
CPU_LOCK='387f9c7a235e601a1f9bc9200609d5a8d95e64f6'
CANDIDATE_BYTES=226384832
BASE_BYTES=219306944
SHAPE=(192,65536)
NAMES=['teacher','base']+[f'upgrade-{i:02d}' for i in range(16)]


def write_json(path,value):
    # Preserve the original Windows receipt bytes on every regeneration platform.
    temporary=path.with_suffix('.json.tmp')
    temporary.write_bytes((json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n').replace('\n','\r\n').encode('utf8'))
    temporary.replace(path)


def tensor_audit(base,path,layer):
    target=inspect(path,tensor_table=True)
    if target.keys()!=base.keys() or path.stat().st_size!=CANDIDATE_BYTES:
        raise ValueError(f'Unexpected inventory or size for {path}')
    changed={}
    expected={f'blk.{layer}.{key}.weight' for key in FORMATS}
    for key,new in target.items():
        old=base[key]
        if new['shape']!=old['shape']:
            raise ValueError(f'Shape changed at {key}')
        if key in expected:
            if old['type']!='Q4_0' or new['type']!='Q8_0' or old['sha256']==new['sha256']:
                raise ValueError(f'Invalid precision upgrade at {key}')
            changed[key]={'base':old['sha256'],'upgrade':new['sha256'],'shape':old['shape']}
        elif (new['type'],new['sha256'])!=(old['type'],old['sha256']):
            raise ValueError(f'Unexpected intervention at {key}')
    if set(changed)!=expected:
        raise ValueError('Missing intervention tensors')
    return changed


def logits_name(name):
    return f'{name}-logits.npy' if name in ('teacher','base') else f'{name}.npy'


def capture(runtime,device,path,docs,dest):
    model=Model(runtime,path,threads=4,context_size=512,gpu_layers=99 if device else 0,device=device,embeddings=False)
    temporary=dest.with_suffix('.part.npy')
    try:
        if (model.v,model.d)!=(65536,1024):
            raise ValueError('Unexpected LFM2 shape')
        data=np.lib.format.open_memmap(temporary,mode='w+',dtype='<f4',shape=SHAPE)
        for i,(_,ids) in enumerate(docs):
            rows=stream(model,ids)
            if not np.isfinite(rows).all():
                raise ValueError(f'Nonfinite native output in {dest.name}, document {i}')
            data[4*i:4*i+4]=rows
        data.flush()
        raw_sha=sha_array(data)
        del data
        temporary.replace(dest)
    finally:
        model.close()
    return {'file':dest.name,'bytes':dest.stat().st_size,'sha256':digest_file(dest),'payload_sha256':raw_sha}


def collect(cache,out,dll,quantizer,cpu=False):
    runtime=Runtime(dll)
    device,description=(None,'b13032 CPU') if cpu else select_gpu(runtime)
    lock=CPU_LOCK if cpu else LOCK
    if cpu and ('cpu' not in cache.name.lower() or 'cpu' not in out.name.lower()):
        raise ValueError('Specify dedicated --cache and --out directories containing cpu')
    teacher_path=cache/MODEL
    if digest_file(teacher_path)!=SHA:
        raise ValueError('Wrong source GGUF')
    teacher_head=inspect(teacher_path)
    reader=Model(runtime,teacher_path,threads=4,context_size=512,gpu_layers=0 if cpu else 99,device=device,embeddings=False)
    try:
        docs,eligible,total=validation_panel(reader,cache/'wikitext-103-valid.parquet')
    finally:
        reader.close()
    panel=[{'doc':key,'position':p,'target':ids[p],'context':ids[:p]} for key,ids in docs for p in POSITIONS]
    write_json(cache/'panel.json',panel)
    write_json(out/'panel.json',panel)
    base_path,base_args=quantize(cache,quantizer,None)
    base_head=inspect(base_path)
    if base_path.stat().st_size!=BASE_BYTES or teacher_head['tokenizer_sha256']!=base_head['tokenizer_sha256']:
        raise ValueError('Incorrect Q4 base size or tokenizer')
    base_table=inspect(base_path,tensor_table=True)
    src_table=inspect(teacher_path,tensor_table=True)
    if len(src_table)!=148 or base_table.keys()!=src_table.keys() or any(
            weight['shape']!=base_table[name]['shape'] for name,weight in src_table.items()):
        raise ValueError('Base tensor name or shape mismatch')
    write_json(out/'tensor-inventory.json',{'teacher':src_table,'base':base_table})
    manifest={'preregistration':lock,'gguf_revision':REV,'source_model':MODEL,'teacher_sha256':SHA,
              'corpus_revision':CORPUS_REV,'corpus_sha256':CORPUS_SHA,'split':'validation',
              'articles':total,'eligible':eligible,'selected':len(docs),'panel_sha256':digest_file(cache/'panel.json'),
              'vocab':65536,'hidden_dimension':1024,'logit_shape':list(SHAPE),'positions':list(POSITIONS),
              'tensor_count':len(src_table),'saved_bytes':teacher_path.stat().st_size-CANDIDATE_BYTES,
              'tensor_inventory_sha256':digest_file(out/'tensor-inventory.json'),
              'candidate_bytes':CANDIDATE_BYTES,'base_bytes':BASE_BYTES,'teacher_bytes':teacher_path.stat().st_size,
              'backend':description,'llama_cpp_build':'b13032','n_gpu_layers':0 if cpu else 99,'n_ctx_batch_ubatch':512,
              'quantizer_sha256':digest_file(quantizer),'dll_sha256':{p.name:digest_file(p) for p in sorted(dll.glob('*.dll'))
                                                                     if cpu or p.name in VULKAN_DLLS},
              'logit_format':'C-order little-endian float32 NPY; payload_sha256 excludes NPY header',
              'row_order':'doc key ascending, then observed prefix length ascending','variants':{}}
    receipt_dir=cache/'receipts'
    receipt_dir.mkdir(exist_ok=True)
    for index,name in enumerate(NAMES):
        layer=index-2
        target=cache/logits_name(name)
        receipt=receipt_dir/f'{name}.json'
        if receipt.is_file() and target.is_file():
            previous=json.loads(receipt.read_text(encoding='utf8'))
            if (previous['lock']==lock and previous['panel_sha256']==manifest['panel_sha256']
                    and previous['logits']['sha256']==digest_file(target) and previous['backend']==description
                    and previous['dll_sha256']==manifest['dll_sha256']):
                manifest['variants'][name]=previous
                continue
            raise ValueError(f'Prior receipt mismatch for {name}')
        started=time.perf_counter()
        if name=='teacher':
            path,args=teacher_path,[]
        elif name=='base':
            path,args=base_path,base_args
        else:
            path,args=quantize(cache,quantizer,layer)
        changed=tensor_audit(base_table,path,layer) if layer>=0 else {}
        head=inspect(path)
        if (head['tokenizer_sha256']!=teacher_head['tokenizer_sha256'] or not head['tied']
                or (layer>=0 and head['sha256']!=base_head['sha256'])):
            raise ValueError(f'Unexpected head or tokenizer for {name}')
        record={'lock':lock,'panel_sha256':manifest['panel_sha256'],'backend':description,'dll_sha256':manifest['dll_sha256'],
                'gguf_file':path.name,'gguf_sha256':digest_file(path),'gguf_bytes':path.stat().st_size,'head':head,
                'command':args,'changed_tensors':changed,'unchanged_tensors_from_base':len(base_table)-3 if layer>=0 else None,
                'logits':capture(runtime,device,path,docs,target)}
        record['seconds']=time.perf_counter()-started
        write_json(receipt,record)
        manifest['variants'][name]=record
        write_json(cache/'manifest-progress.json',manifest)
        print(f"{name} captured {record['seconds']:.1f} s",flush=True)
        if layer>=0:
            path.unlink()
    write_json(out/'manifest.json',manifest)


def score(cache,out):
    manifest=json.loads((out/'manifest.json').read_text(encoding='utf8'))
    panel=json.loads((out/'panel.json').read_text(encoding='utf8'))
    if list(sorted(manifest['variants']))!=sorted(NAMES) or len(panel)!=SHAPE[0]:
        raise ValueError('Incomplete native collection')
    scores=None
    rows=[]
    for index,name in enumerate(NAMES):
        receipt=manifest['variants'][name]['logits']
        path=cache/receipt['file']
        z=np.load(path,mmap_mode='r',allow_pickle=False)
        if z.shape!=SHAPE or z.dtype!=np.dtype('<f4') or sha_array(z)!=receipt['payload_sha256']:
            raise ValueError(f'Logits failed payload verification for {name}')
        if scores is None:
            scores=Scores(z)
            cache_files={}
            for k,(ids,head) in scores.cache.items():
                compact_ids=ids.astype('<u2')
                bits=(head.view(np.uint32)>>16).astype('<u2')
                dest=cache/f'teacher-top-{k}.npz'
                np.savez(dest,ids=compact_ids,head_bf16=bits)
                cache_files[str(k)]={'archive':dest.name,'rows':len(z),'k':k,
                                     'ids_u16le_sha256':sha_array(compact_ids),'head_bf16le_sha256':sha_array(bits)}
            write_json(out/'teacher-topk.json',cache_files)
        rows.extend(dict(variant=name,**row) for row in scores.measure(z,panel,index-2))
    write_csv(out/'measurements.csv',rows)
    print(f'{len(rows)} dense/upstream reader rows',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['collect','score','all'])
    p.add_argument('--cache',type=Path,default=Path('build/lfm-transfer'))
    p.add_argument('--out',type=Path,default=Path('results/lfm-transfer'))
    p.add_argument('--quantizer',type=Path,default=Path('build/native-ranking/llama-bin/llama-quantize.exe'))
    p.add_argument('--dll',type=Path,default=Path('build/lfm-transfer/vulkan-bin'))
    p.add_argument('--cpu',action='store_true')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.action!='score':
        collect(args.cache.resolve(),args.out.resolve(),args.dll.resolve(),args.quantizer.resolve(),args.cpu)
    if args.action!='collect':
        score(args.cache.resolve(),args.out.resolve())
