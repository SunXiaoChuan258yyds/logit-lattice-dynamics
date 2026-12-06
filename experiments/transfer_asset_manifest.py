"""Inventory the actual separately held transfer reproduction inputs without copying or archiving them."""
import argparse
import csv
import json
from pathlib import Path
from urllib.request import Request,urlopen

from rank_hidden_control import write_csv
from rank_native_gguf import digest_file


TERMS={
    'lfm2-license.txt':'https://huggingface.co/LiquidAI/LFM2-350M-GGUF/raw/8fdc9d526b7ed346b19257551b05816c7912ecc2/LICENSE',
    'qwen-dataset-card.md':'https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits/raw/5294aa9ab94b0956742fc4c6528c21c1c3c08e42/README.md',
    'qwen-base-license.txt':'https://huggingface.co/Qwen/Qwen3.8-Flash-Next/raw/de4b8e4d43b917e7706784d8bb445c9af86a3540/LICENSE',
    'wikitext-card.md':'https://huggingface.co/datasets/Salesforce/wikitext/raw/b08601e04326c79dfdd32d625aee71d232d685c3/README.md',
    'llama-cpp-license.txt':'https://raw.githubusercontent.com/ggml-org/llama.cpp/845648f8a0a74c018feeb2209df046b16cb7522a/LICENSE'}


def fetch_terms(repo,out):
    root=repo/'build/lfm-transfer/source-terms'
    root.mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    data={}
    for name,url in TERMS.items():
        dest=root/name
        with urlopen(Request(url,headers={'User-Agent':'transfer-reproduction'}),timeout=45) as resp:
            raw=resp.read()
        if len(raw)<200 or raw.lstrip().startswith(b'<'):
            raise ValueError(f'Unexpected terms document at {url}')
        dest.write_bytes(raw)
        data[name]=dict(source=url,local_path=dest.relative_to(repo).as_posix(),sha256=digest_file(dest),bytes=len(raw))
    (out/'source-terms.json').write_bytes((json.dumps(data,indent=2,sort_keys=True)+'\n').encode())


def inventory(repo,out):
    rows=[]
    def add(rel,kind,expected=None):
        path=repo/rel
        value=digest_file(path)
        if expected and expected!=value:
            raise ValueError(f'Archive receipt mismatch at {path}')
        rows.append(dict(group=kind,path=path.relative_to(repo).as_posix(),bytes=path.stat().st_size,sha256=value))
    for run in ('lfm-transfer','lfm-transfer-cpu'):
        root=Path('build')/run
        with (repo/'results'/run/'manifest.json').open(encoding='utf8') as f:
            m=json.load(f)
        for v in m['variants'].values():
            z=v['logits']
            add(root/z['file'],f'{run}-raw',z['sha256'])
        for key in ('teacher','base'):
            v=m['variants'][key]
            add(root/v['gguf_file'],f'{run}-weights',v['gguf_sha256'])
        add(root/'wikitext-103-valid.parquet',f'{run}-corpus',m['corpus_sha256'])
        for p in sorted((repo/root).glob('teacher-top-*.npz')):
            add(p.relative_to(repo),f'{run}-cache-head')
    hf=Path('build/lfm-transfer/hf-original')
    for n in ('config.json','tokenizer.json','tokenizer_config.json','generation_config.json','special_tokens_map.json','model.safetensors','independent-prefix-logits.npy'):
        add(hf/n,'original-reference')
    qroot=Path('build/qwen-public-transfer')
    with (repo/'results/rank-public-transfer/ranges.csv').open(encoding='utf8',newline='') as f:
        for block in csv.DictReader(f):
            add(qroot/block['path'],'qwen-local-range',block['sha256'])
    for path in sorted((repo/qroot/'metadata').rglob('*')):
        if path.is_file():
            add(path.relative_to(repo),'qwen-input-metadata')
    for data in json.loads((out/'source-terms.json').read_bytes()).values():
        add(data['local_path'],'upstream-terms',data['sha256'])
    groups={}
    for row in rows:
        entry=groups.setdefault(row['group'],dict(files=0,logical_bytes=0))
        entry['files']+=1
        entry['logical_bytes']+=row['bytes']
    if groups['qwen-local-range']!={'files':240,'logical_bytes':1907097600}:
        raise ValueError('Incomplete Qwen local ranges')
    out.mkdir(exist_ok=True,parents=True)
    write_csv(out/'local-inputs.csv',rows)
    data=dict(groups=groups,files=len(rows),logical_bytes=sum(r['bytes'] for r in rows),
              sha256=digest_file(out/'local-inputs.csv'),size_scope='manifest entries; hardlinked source inputs counted at each path')
    (out/'inventory.json').write_bytes((json.dumps(data,indent=2,sort_keys=True)+'\n').encode())
    print(json.dumps(data,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repository',type=Path,default=Path('.'))
    p.add_argument('--out',type=Path,default=Path('results/transfer-assets'))
    p.add_argument('--fetch-terms',action='store_true')
    a=p.parse_args()
    if a.fetch_terms:
        fetch_terms(a.repository.resolve(),a.out)
    else:
        inventory(a.repository.resolve(),a.out)
