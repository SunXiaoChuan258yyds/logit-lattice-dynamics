"""Collect and score thirty fixed-byte single-block Q8_0 interventions on WikiText."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from rank_consumer import cached_kld_rows, encode_teacher
from rank_hidden_control import Projection, compress, expand, logsoftmax, write_csv
from rank_native_api import Model, Runtime
from rank_native_collect import POSITIONS, REVISION, WEIGHT, write_json
from rank_native_fetch import fetch
from rank_native_gguf import digest_file, inspect
from storage_logits import CORPUS, articles


LOCK='1caead80d6dcc0700e8b6dd06fcd44f2309d2b40'
CORPUS_REV='b08601e04326c79dfdd32d625aee71d232d685c3'
URL=f'https://huggingface.co/datasets/Salesforce/wikitext/resolve/{CORPUS_REV}/wikitext-103-raw-v1/test-00000-of-00001.parquet'
FORMATS=(512,8192,32768)
PROJECTIONS={'attn_k','attn_output','attn_q','attn_v','ffn_down','ffn_gate','ffn_up'}
SIZE=267567680


def hash_array(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()


def documents(model,parquet):
    all_docs=articles(parquet)
    chosen=[]
    for key,text in sorted(all_docs.items()):
        ids=model.tokens(text)[:33]
        if len(ids)==33:
            chosen.append((key,ids))
        if len(chosen)==59:
            break
    if len(chosen)!=59:
        raise ValueError('Fewer than 59 eligible WikiText test documents')
    return chosen


def capture(model,docs):
    z=np.empty((len(docs)*4,model.v),dtype='<f4')
    hidden=np.empty((len(docs)*4,model.d),dtype='<f4')
    for i,(_,ids) in enumerate(docs):
        batch=slice(i*4,i*4+4)
        z[batch],hidden[batch]=model.decode(ids[:32],POSITIONS)
    if not np.isfinite(z).all() or not np.isfinite(hidden).all():
        raise ValueError('Nonfinite native output')
    return z,hidden


def replay(kernel,bits):
    blocks=[]
    for start in range(0,len(bits),kernel.batch):
        h=expand(bits[start:start+kernel.batch])
        padded=np.zeros((kernel.batch,kernel.d),np.float32)
        padded[:len(h)]=h
        blocks.append(kernel(padded)[:len(h)].copy())
    return np.concatenate(blocks)


def build(cache,path,source,layer):
    opts=['--token-embedding-type','bf16','--output-tensor-type','bf16',
          '--tensor-type',rf'^blk\.{layer}\.=q8_0','--tensor-type','.*=bf16']
    args=[str(cache/'llama-bin/llama-quantize.exe'),*opts,source.name,path.name,'Q8_0','4']
    with (cache/'layer-partials'/f'quantize-{layer:02d}.log').open('wb') as log:
        subprocess.run(args,cwd=cache,stdout=log,stderr=subprocess.STDOUT,check=True)
    return [Path(args[0]).name,*args[1:]]


def tensor_audit(source_table,target,layer):
    table=inspect(target,tensor_table=True)
    wanted={f'blk.{layer}.{p}.weight' for p in PROJECTIONS}
    if table.keys()!=source_table.keys() or len(table)!=272:
        raise ValueError('Tensor inventory changed')
    updated={}
    for name,old in source_table.items():
        new=table[name]
        if old['shape']!=new['shape']:
            raise ValueError(f'Shape mismatch at {name}')
        if name in wanted:
            if old['type']!='BF16' or new['type']!='Q8_0' or new['sha256']==old['sha256']:
                raise ValueError(f'Incorrect intervention at {name}')
            updated[name]=new['sha256']
        elif old['type']!=new['type'] or old['sha256']!=new['sha256']:
            raise ValueError(f'Unexpected change to {name}')
    if set(updated)!=wanted or target.stat().st_size!=SIZE:
        raise ValueError('Intervention list or file size mismatch')
    return updated


class Scores:
    def __init__(self,z):
        self.lp=logsoftmax(z)
        self.p=np.exp(self.lp)
        self.cache={}
        self.floor={}
        for k in FORMATS:
            self.cache[k]=encode_teacher(z,k)
            ids,lp=self.cache[k]
            self.floor[k]=np.maximum(cached_kld_rows(ids,lp,z,z.shape[1]),0)

    def measure(self,z,panel,layer):
        result={k:[] for k in FORMATS}
        truth=[]
        for start in range(0,len(z),16):
            s=slice(start,start+16)
            truth.extend(np.sum(self.p[s]*(self.lp[s]-logsoftmax(z[s])),axis=1).tolist())
            for k in FORMATS:
                ids,lp=self.cache[k]
                raw=cached_kld_rows(ids[s],lp[s],z[s],z.shape[1])
                result[k].extend(raw.tolist())
        rows=[]
        for i,r in enumerate(panel):
            values=dict(doc=r['doc'],position=r['position'],layer=layer,true_kl=truth[i])
            for k in FORMATS:
                score=result[k][i]
                values[f'k{k}']=max(score,0.)
                values[f'floor{k}']=float(self.floor[k][i])
                values[f'raw{k}']=score
            if not np.isfinite([v for k,v in values.items() if k!='doc']).all():
                raise ValueError('Nonfinite full or sparse score')
            rows.append(values)
        return rows


def run(cache,out):
    cache,out=cache.resolve(),out.resolve()
    parts=cache/'layer-partials'
    parts.mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    model_file=cache/'SmolLM2-135M-BF16.gguf'
    if digest_file(model_file)!=WEIGHT:
        raise ValueError('Incorrect reference GGUF')
    head=inspect(model_file)
    parquet=cache/'wikitext-103-test.parquet'
    fetch(parquet,URL,CORPUS)
    source_table=inspect(model_file,tensor_table=True)
    source_fingerprint=hashlib.sha256(json.dumps(source_table,sort_keys=True).encode('ascii')).hexdigest()
    runtime=Runtime(cache/'llama-bin')
    candidate=cache/'single-layer-candidate.gguf'
    manifest=dict(lock=LOCK,reference_model_rev=REVISION,weight_sha256=WEIGHT,corpus_revision=CORPUS_REV,
                  corpus_sha256=CORPUS,source_table_sha256=source_fingerprint,candidate_bytes=SIZE,
                  teacher_bytes=model_file.stat().st_size,saved_bytes=model_file.stat().st_size-SIZE,
                  vocabulary=49152,dimension=576,rows=236,documents=59,positions=list(POSITIONS),
                  score_cache_sizes=list(FORMATS),variants={},teacher_head=head,
                  native_stream='C-order little-endian FP32, row then vocabulary, no header',
                  hidden_format='NumPy uint16, little-endian BF16 bit patterns, shape [236,576]')
    teacher=Model(runtime,model_file)
    try:
        docs=documents(teacher,parquet)
    finally:
        teacher.close()
    panel=[dict(doc=doc,position=pos,target=ids[pos],context=ids[:pos]) for doc,ids in docs for pos in POSITIONS]
    write_json(out/'panel.json',panel)
    manifest['panel_sha256']=digest_file(out/'panel.json')
    rows=[]
    for index in range(-1,30):
        name='teacher' if index<0 else f'layer{index:02d}'
        started=time.perf_counter()
        path=model_file if index<0 else candidate
        if index>=0:
            command=build(cache,path,model_file,index)
            updated=tensor_audit(source_table,path,index)
        h=inspect(path)
        if any(h[k]!=head[k] for k in ('sha256','type','shape','tokenizer_sha256','tied')):
            raise ValueError('Unexpected head or vocabulary')
        model=Model(runtime,path)
        try:
            z,orig=capture(model,docs)
        finally:
            model.close()
        file=out/f'hidden-{name}.npy'
        np.save(file,compress(orig),allow_pickle=False)
        stored=np.load(file,allow_pickle=False)
        kernel=Projection(cache/'llama-bin',model_file,head)
        try:
            restored=replay(kernel,stored)
        finally:
            kernel.close()
        native_hash=hash_array(z)
        if hash_array(restored)!=native_hash:
            raise ArithmeticError(f'BF16 replay mismatched native C-order FP32 bytes ({name})')
        del restored,orig
        rec=dict(name=name,file=file.name,hidden_sha256=digest_file(file),native_sha256=native_hash,
                 replay_sha256=native_hash,gguf_bytes=path.stat().st_size,gguf_sha256=digest_file(path))
        if index<0:
            score=Scores(z)
        else:
            rec.update(changed_tensors=updated,unchanged_tensors=265,command=command)
            layer_results=score.measure(z,panel,index)
            write_csv(parts/f'measurements-{index:02d}.csv',layer_results)
            rows.extend(layer_results)
            candidate.unlink()
        del z
        rec['seconds']=time.perf_counter()-started
        manifest['variants'][name]=rec
        write_json(out/'manifest.json',manifest)
        print(f'Completed {name} ({rec["seconds"]:.1f}s), native stream and replay agree',flush=True)
    if len(rows)!=236*30:
        raise ValueError('Incomplete layer score grid')
    write_csv(out/'measurements.csv',rows)
    manifest['measurements_sha256']=digest_file(out/'measurements.csv')
    write_json(out/'manifest.json',manifest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=Path('build/native-ranking'))
    p.add_argument('--out',type=Path,default=Path('results/layer-selection'))
    args=p.parse_args()
    run(args.cache,args.out)
