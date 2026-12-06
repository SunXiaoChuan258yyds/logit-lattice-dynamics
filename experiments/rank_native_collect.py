"""Collect native causal logits and hidden states for the frozen SmolLM2 ranking panel."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np

from probe_rows import DOCUMENT_SHA, POSITIONS, document_texts
from rank_native_api import Model, Runtime
from rank_native_gguf import digest_file, inspect


LOCK = '3aef3782facc9be6ac867fb5af986a3dd1d14deb'
WEIGHT = '9d00c56fe60a70659db0d905dfec6b95ea52b8d5f3f8c9b1229448b04402e6bf'
REVISION = '1076b85d135017971845b19b8d07df1479155988'
CANDIDATES = ['fixed-Q4_0', 'fixed-Q4_1', 'fixed-Q5_0', 'fixed-Q5_1', 'fixed-Q8_0', 'default-Q4_0', 'default-Q8_0']


def write_json(path, value):
    partial = path.with_suffix('.json.tmp')
    partial.write_text(json.dumps(value, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    os.replace(partial, path)


def select(model, corpus):
    docs = []
    for key, text in document_texts(corpus):
        ids = model.tokens(text)[:33]
        if len(ids) == 33:
            docs.append((key, ids))
        if len(docs) == 48:
            break
    if len(docs) != 48:
        raise ValueError('Insufficient eligible EWT documents')
    return docs


def capture(model, docs, output, name):
    scores = np.empty((192, model.v), dtype=np.float32)
    hidden = np.empty((192, model.d), dtype=np.float32)
    for i, (_, ids) in enumerate(docs):
        sl = slice(4*i,4*i+4)
        scores[sl], hidden[sl] = model.decode(ids[:32], POSITIONS)
    if not np.isfinite(scores).all() or not np.isfinite(hidden).all():
        raise ArithmeticError('Nonfinite native results')
    info = {}
    for kind, arr in [('hidden',hidden), ('scores',scores)]:
        path = output / f'{kind}-{name}.npy'
        tmp = path.with_suffix('.part.npy')
        np.save(tmp,arr,allow_pickle=False)
        os.replace(tmp,path)
        info[kind] = path.name
        info[kind+'_sha256'] = digest_file(path)
    return info


def prepare(output, source, name):
    preset, fmt = name.split('-')
    path = output / 'candidate.gguf'
    switches = ['--token-embedding-type','bf16','--output-tensor-type','bf16'] if preset=='fixed' else []
    binary = output/'llama-bin/llama-quantize.exe'
    argv = [str(binary), *switches, source.name, path.name, fmt, '4']
    with (output/f'quantize-{name}.log').open('wb') as log:
        subprocess.run(argv, cwd=output, stdout=log, stderr=subprocess.STDOUT, check=True)
    return path, [binary.name,*argv[1:]]


def collect(output, corpus):
    output = output.resolve()
    source = output/'SmolLM2-135M-BF16.gguf'
    if digest_file(source) != WEIGHT:
        raise ValueError('Unexpected source GGUF')
    teacher_head = inspect(source)
    if teacher_head['shape'] != [49152,576] or not teacher_head['tied'] or teacher_head['type'] != 'BF16':
        raise ValueError(f'Unexpected source head: {teacher_head}')
    runtime = Runtime(output/'llama-bin')
    with (output/'llama-bin/llama.dll').open('rb') as stream:
        if stream.read(2) != b'MZ':
            raise ValueError('This reproduction requires the specified Windows release')
    manifest_path = output/'manifest.json'
    manifest = dict(lock=LOCK, model='ggml-org/SmolLM2-135M-GGUF', revision=REVISION, weight_sha256=WEIGHT,
                    llama_cpp='b13032', archive_sha256='04c1a3b5716e9b84843325049d6acca03e5a5ade3a8d2345f6e1546f155c1d68',
                    inference_dll_sha256=digest_file(output/'llama-bin/llama.dll'),
                    quantizer_dll_sha256=digest_file(output/'llama-bin/llama-quantize-impl.dll'),
                    host=platform.platform(), cpu=platform.processor(), numpy=np.__version__,
                    python=platform.python_version(), vocabulary=49152, dimension=576, rows=192,
                    docs=48, positions=list(POSITIONS), head=teacher_head, panel='panel.json', corpus_sha256=DOCUMENT_SHA,
                    candidates=CANDIDATES, outputs={})
    write_json(manifest_path,manifest)
    docs = None
    for name in ['teacher', *CANDIDATES]:
        start = time.perf_counter()
        path, command = (source,[]) if name=='teacher' else prepare(output,source,name)
        head = inspect(path)
        if (not head['tied'] or head['shape']!=teacher_head['shape'] or head['tokenizer_sha256']!=teacher_head['tokenizer_sha256']):
            raise ValueError(f'Tokenizer or architecture changed: {name}: {head}')
        if (head['sha256']==teacher_head['sha256']) != (name=='teacher' or name.startswith('fixed-')):
            raise ValueError(f'Unexpected head match: {name}: {head}')
        current = Model(runtime,path)
        try:
            if (current.v,current.d) != (49152,576):
                raise ValueError('Incorrect native dimensions')
            if docs is None:
                docs = select(current,corpus)
                panel = [dict(doc=key,position=pos,target=ids[pos],context=ids[:pos])
                         for key,ids in docs for pos in POSITIONS]
                write_json(output/'panel.json',panel)
                manifest['panel_sha256']=digest_file(output/'panel.json')
            record = capture(current,docs,output,name)
        finally:
            current.close()
        record.update(head=head, quantizer_command=command, gguf_sha256=digest_file(path),
                      gguf_bytes=path.stat().st_size, seconds=time.perf_counter()-start)
        manifest['outputs'][name] = record
        write_json(manifest_path,manifest)
        print(f'Completed {name}: {record["seconds"]:.1f}s', flush=True)
        if name!='teacher':
            path.unlink()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--corpus', type=Path, required=True)
    args = parser.parse_args()
    collect(args.output,args.corpus)
