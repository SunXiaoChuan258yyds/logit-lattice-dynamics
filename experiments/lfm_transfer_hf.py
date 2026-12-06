"""Independent Transformers teacher check on the first two WikiText validation articles."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


REV='f37d3f5c8c5484bc01dad379a595cf4c68c4e70e'
SHA='387638dc889ff1a1395c3c2ab9605211e4c7e16f2d375361dd4e423b909a254e'
POSITIONS=(128,256,384,512)


def fetch_source(root):
    from urllib.request import urlopen
    from rank_native_fetch import fetch
    root.mkdir(parents=True,exist_ok=True)
    prefix=f'https://huggingface.co/LiquidAI/LFM2-350M/resolve/{REV}/'
    for n in ('config.json','tokenizer.json','tokenizer_config.json','generation_config.json','special_tokens_map.json'):
        (root/n).write_bytes(urlopen(prefix+n,timeout=120).read())
    fetch(root/'model.safetensors',prefix+'model.safetensors',SHA)


def source_text(cache,out):
    from lfm_transfer import CORPUS_SHA
    from storage_logits import articles
    panel=json.loads((out/'panel.json').read_bytes())
    docs=articles(cache/'wikitext-103-valid.parquet',expected_sha=CORPUS_SHA)
    (cache/'hf-original'/'two-articles.json').write_text(json.dumps([docs[panel[i]['doc']] for i in (0,4)]),encoding='utf8')


def compare(cache,cpu,out,root):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from rank_hidden_control import logsoftmax,write_csv
    from rank_native_gguf import digest_file
    if digest_file(root/'model.safetensors')!=SHA:
        raise ValueError('Wrong official Transformers weights')
    model=AutoModelForCausalLM.from_pretrained(root,local_files_only=True,dtype=torch.float32,
                attn_implementation='eager').to('cuda').eval()
    tokenizer=AutoTokenizer.from_pretrained(root,local_files_only=True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    embedding=model.get_input_embeddings().weight
    reduced=embedding.detach().to(dtype=torch.float16,device='cpu').contiguous().numpy()
    head_sha=hashlib.sha256(memoryview(reduced).cast('B')).hexdigest()
    del reduced
    expected=json.loads((out/'manifest.json').read_bytes())['variants']['teacher']['head']['sha256']
    if head_sha!=expected:
        raise ValueError('Independent original embedding weights do not match the GGUF F16 head')
    panel=json.loads((out/'panel.json').read_bytes())[:8]
    gpu=np.load(cache/'teacher-logits.npy',mmap_mode='r')[:8]
    host=np.load(cpu/'teacher-logits.npy',mmap_mode='r')[:8]
    texts=json.loads((root/'two-articles.json').read_bytes())
    solo=[]
    long=[]
    with torch.inference_mode():
        for i,text in enumerate(texts):
            ids=tokenizer.encode(text,add_special_tokens=False)
            for j,p in enumerate(POSITIONS):
                row=panel[4*i+j]
                if ids[:p]!=row['context'] or ids[p]!=row['target']:
                    raise ValueError('Original tokenizer disagreement on a scored prefix or target')
                x=torch.tensor([ids[:p]],dtype=torch.long,device='cuda')
                z=model(x,use_cache=False,logits_to_keep=1).logits[0,-1].float().cpu().numpy()
                solo.append(z)
            x=torch.tensor([ids[:512]],dtype=torch.long,device='cuda')
            four=model(x,use_cache=False).logits[0,[p-1 for p in POSITIONS]].float().cpu().numpy()
            long.extend(four)
    solo=np.stack(solo)
    np.save(root/'independent-prefix-logits.npy',solo)
    rows=[]
    agg={}
    t=logsoftmax(solo)
    for key,z in [('native_vulkan',gpu),('native_cpu',host),('transformers_packed',np.stack(long))]:
        recent=[]
        logq=logsoftmax(z)
        for i,r in enumerate(panel):
            k=r['target']
            vals=dict(backend=key,doc=r['doc'],position=r['position'],target=k,
                      max_abs_logit=float(np.max(abs(solo[i]-z[i]))),
                      hf_to_backend_kl=float(np.sum(np.exp(t[i])*(t[i]-logq[i]))),
                      backend_to_hf_kl=float(np.sum(np.exp(logq[i])*(logq[i]-t[i]))),
                      hf_nll=float(-t[i,k]),backend_nll=float(-logq[i,k]),
                      hf_argmax=int(solo[i].argmax()),backend_argmax=int(z[i].argmax()))
            recent.append(vals)
        rows.extend(recent)
        agg[key]={k:float(np.mean([r[k] for r in recent])) for k in ('hf_to_backend_kl','backend_to_hf_kl','hf_nll','backend_nll')}
        agg[key].update(argmax_agreement=sum(r['hf_argmax']==r['backend_argmax'] for r in recent),
                        max_abs_logit=max(r['max_abs_logit'] for r in recent))
    receipt=dict(source_revision=REV,source_sha256=SHA,gguf_embedding_f16_sha256=head_sha,
                 dtype='float32 original BF16 weights; TF32 disabled; eager attention; no cache',
                 torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
                 rows=8,metrics=agg,solo_payload_sha256=hashlib.sha256(solo.tobytes()).hexdigest())
    write_csv(out/'reference-hf-rows.csv',rows)
    (out/'reference-hf.json').write_bytes((json.dumps(receipt,indent=2,sort_keys=True)+'\n').encode())
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['fetch','texts','compare'])
    p.add_argument('--cache',type=Path,default=Path('build/lfm-transfer'))
    p.add_argument('--cpu',type=Path,default=Path('build/lfm-transfer-cpu'))
    p.add_argument('--out',type=Path,default=Path('results/lfm-transfer'))
    a=p.parse_args()
    src=a.cache/'hf-original'
    if a.action=='fetch': fetch_source(src)
    elif a.action=='texts': source_text(a.cache,a.out)
    else: compare(a.cache,a.cpu,a.out,src)
