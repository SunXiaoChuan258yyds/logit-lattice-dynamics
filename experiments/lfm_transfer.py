"""Native LFM2 FFN upgrades on a whole-model Q4_0 checkpoint, with streamed logits."""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
from zipfile import ZipFile

import numpy as np

from rank_hidden_control import Projection
from rank_native_api import Batch, Model, Runtime
from rank_native_fetch import BINARY, fetch
from rank_native_gguf import digest_file, inspect
from storage_logits import articles


REV='8fdc9d526b7ed346b19257551b05816c7912ecc2'
MODEL='LFM2-350M-F16.gguf'
SHA='379ffdcbf08147c0313f6f1ce7ff558a2bc935eda633f4b46c52347032419c42'
CORPUS_REV='b08601e04326c79dfdd32d625aee71d232d685c3'
CORPUS_SHA='204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c'
POSITIONS=(128,256,384,512)
FORMATS=('ffn_gate','ffn_up','ffn_down')
URL=f'https://huggingface.co/datasets/Salesforce/wikitext/resolve/{CORPUS_REV}/wikitext-103-raw-v1/validation-00000-of-00001.parquet'
VULKAN_SHA='38e7b2b7f670672fa0e5175dcf4f1f9f5ed70a99f7e75f40d6c00731c5788319'
VULKAN_DLLS={'ggml-base.dll','ggml.dll','ggml-vulkan.dll','ggml-cpu-alderlake.dll',
             'ggml-cpu-x64.dll','libomp.dll','llama.dll'}


def sha_array(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()


def select_gpu(runtime):
    lib=runtime.ggml
    base=C.CDLL(str(Path(lib._name).with_name('ggml-base.dll')))
    for dll,name,restype,args in [(lib,'count',C.c_size_t,[]),(lib,'get',C.c_void_p,[C.c_size_t]),
                              (base,'name',C.c_char_p,[C.c_void_p]),(base,'description',C.c_char_p,[C.c_void_p])]:
        f=getattr(dll,'ggml_backend_dev_'+name)
        f.argtypes,f.restype=args,restype
    for i in range(lib.ggml_backend_dev_count()):
        device=lib.ggml_backend_dev_get(i)
        desc=base.ggml_backend_dev_description(device).decode()
        if 'RTX 4060' in desc and base.ggml_backend_dev_name(device).decode().startswith('Vulkan'):
            return device,desc
    raise RuntimeError('Requested RTX 4060 Vulkan compute device missing')


def validation_panel(model,parquet):
    corpus=articles(parquet, expected_sha=CORPUS_SHA)
    eligible=[]
    for key,doc in sorted(corpus.items()):
        ids=model.tokens(doc)
        if len(ids)>=513:
            eligible.append((key,ids[:513]))
    if len(eligible)<48:
        raise ValueError(f'Only {len(eligible)} eligible articles')
    return eligible[:48],len(eligible),len(corpus)


def stream(model,ids,*,hidden=False):
    """Read four positions of a single causal forward. LFM2 has distinct logits/embedding graphs."""
    ids=np.ascontiguousarray(ids[:512],dtype=np.int32)
    if ids.shape!=(512,):
        raise ValueError('A complete 512-token prompt is required')
    api,ctx=model.api,model.context
    api.memory_clear(api.get_memory(ctx),True)
    api.set_embeddings(ctx,hidden)
    mask=np.zeros(len(ids),dtype=np.int8)
    mask[np.array(POSITIONS)-1]=1
    batch=Batch(len(ids),ids.ctypes.data,None,None,None,None,mask.ctypes.data)
    rc=api.decode(ctx,batch)
    if rc:
        raise RuntimeError(f'llama_decode returned {rc}')
    result=[]
    fn,width=(api.get_embeddings_ith,model.d) if hidden else (api.get_logits_ith,model.v)
    for pos in POSITIONS:
        ptr=fn(ctx,pos-1)
        if not ptr:
            raise RuntimeError('Missing stream output')
        result.append(np.ctypeslib.as_array(ptr,shape=(width,)).copy())
    return np.stack(result)


def setup(root):
    root.mkdir(parents=True,exist_ok=True)
    fetch(root/MODEL,f'https://huggingface.co/LiquidAI/LFM2-350M-GGUF/resolve/{REV}/{MODEL}',SHA)
    fetch(root/'wikitext-103-valid.parquet',URL,CORPUS_SHA)


def setup_binaries(root):
    root.mkdir(parents=True,exist_ok=True)
    for arch,sha,folder in [('cpu',BINARY,'cpu-bin'),('vulkan',VULKAN_SHA,'vulkan-bin')]:
        archive=root/f'llama-b13032-bin-win-{arch}-x64.zip'
        fetch(archive,'https://github.com/ggml-org/llama.cpp/releases/download/b13032/'+archive.name,sha)
        target=root/folder
        target.mkdir(exist_ok=True)
        with ZipFile(archive) as z:
            for item in z.infolist():
                name=Path(item.filename).name
                include=name in VULKAN_DLLS if arch=='vulkan' else (name.endswith('.dll') or name=='llama-quantize.exe')
                if include:
                    with z.open(item) as src,(target/name).open('wb') as dest:
                        shutil.copyfileobj(src,dest)


def synth_check(root,dll,source,cpu):
    runtime=Runtime(dll)
    device,desc=(None,'CPU') if cpu else select_gpu(runtime)
    model=Model(runtime,source,threads=4,context_size=512,gpu_layers=0 if cpu else 99,device=device,embeddings=False)
    try:
        docs,n,total=validation_panel(model,root/'wikitext-103-valid.parquet')
        tokens=model.tokens('The river curves beside a field. A bridge joins two villages. ' * 65)
        start=time.perf_counter()
        z=stream(model,tokens)
        seconds=time.perf_counter()-start
        h=stream(model,tokens,hidden=True)
        repeat=stream(model,tokens)
        modified=tokens[:128]+list(reversed(tokens[128:512]))
        prefix_check=stream(model,modified)[0]
        head=inspect(source)
        op=Projection(dll,source,head,batch=1)
        try:
            zhat=np.concatenate([op(row[None]) for row in h])
        finally:
            op.close()
        return dict(backend=desc,eligible=n,total=total,chosen=len(docs),synthetic_seconds=seconds,
                    prefix_max_abs=float(np.max(abs(z[0]-prefix_check))),repeat_max_abs=float(np.max(abs(z-repeat))),
                    max_head_error=float(np.max(abs(z-zhat))),bit_exact=(sha_array(z)==sha_array(zhat)),
                    native_sha256=sha_array(z),replayed_sha256=sha_array(zhat),dimensions=[model.v,model.d],
                    head=head)
    finally:
        model.close()


def quantize(cache,quantizer,layer):
    source=cache/MODEL
    name='full-Q4_0' if layer is None else f'upgrade-{layer:02d}'
    path=cache/f'{name}.gguf'
    opts=[] if layer is None else ['--tensor-type',rf'^blk\.{layer}\.ffn_(gate|up|down)\.weight$=q8_0']
    args=[str(quantizer.resolve()),*opts,source.name,path.name,'Q4_0','4']
    with (cache/f'{name}-quantize.log').open('wb') as f:
        subprocess.run(args,cwd=cache,stdout=f,stderr=subprocess.STDOUT,check=True)
    return path,[quantizer.name,*args[1:]]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['fetch','binaries','synthetic'])
    p.add_argument('--cache',type=Path,default=Path('build/lfm-transfer'))
    p.add_argument('--dll',type=Path,default=Path('build/lfm-transfer/vulkan-bin'))
    p.add_argument('--source',type=Path)
    p.add_argument('--cpu',action='store_true')
    a=p.parse_args()
    if a.action=='fetch':
        setup(a.cache)
    elif a.action=='binaries':
        setup_binaries(a.cache)
    else:
        print(json.dumps(synth_check(a.cache.resolve(),a.dll.resolve(),a.source or a.cache/MODEL,a.cpu),indent=2))
