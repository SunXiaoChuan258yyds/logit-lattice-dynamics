"""Generate FP32 logits for the preregistered article panel. No model API is used."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'build/strong-cache'
OUT = ROOT / 'results/storage'
CORPUS = '5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91'
MANIFESTS = {'distilgpt2': 'forecasts/origin/distilgpt2.json',
             'opt-125m': 'results/transfer/run.json',
             'pythia-1b': 'results/transfer-1b/run.json'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
        return h.hexdigest()


def articles(path, expected_sha=CORPUS):
    import pyarrow.parquet as pq
    if file_sha(path) != expected_sha:
        raise ValueError('WikiText parquet bytes differ from the registered source')
    result = {}
    paragraphs = None
    lines = [''] + [v.strip() for v in pq.read_table(path, columns=['text'])['text'].to_pylist()] + ['']
    for index in range(1, len(lines)-1):
        line = lines[index]
        if not line:
            continue
        if not lines[index-1] and not lines[index+1] and line.startswith('=') and line.endswith('='):
            title = line[1:-1].strip()
            if title.startswith('=') and title.endswith('='):
                continue
            key = digest(title.encode('utf8'))
            if key in result:
                raise ValueError('Duplicate title')
            paragraphs = result[key] = []
        elif paragraphs is None:
            raise ValueError('Text before first article title')
        else:
            paragraphs.append(line)
    return {key: '\n'.join(lines) for key, lines in result.items()}


def write_json(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n', encoding='utf8')


def run(args):
    import numpy as np
    import torch
    import transformers
    from checkpoint import git_lock
    from transformers import AutoModelForCausalLM, AutoTokenizer
    git_lock(args.lock, ROOT / 'docs/STORAGE_PROTOCOL.md')
    corpus = json.loads(subprocess.check_output([args.parquet_python, str(Path(__file__)), 'articles', str(args.parquet)],
                        env={k: v for k,v in os.environ.items() if k.upper() != 'PYTHONPATH'}))
    paths = {name: getattr(args, name.replace('-', '_')) for name in MANIFESTS}
    manifests = {name: json.loads((ROOT / value).read_text(encoding='utf8')) for name,value in MANIFESTS.items()}
    all_tokens = {}
    for name, path in paths.items():
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        all_tokens[name] = {key: tokenizer.encode(body, add_special_tokens=False, truncation=True, max_length=513)
                            for key,body in corpus.items()}
    keys = sorted(key for key in corpus if all(len(seq[key]) == 513 for seq in all_tokens.values()))
    joint = sorted(keys, key=lambda k: digest(('joint-r3:'+k).encode()))[:48]
    positions = np.arange(32, 513, 32, dtype=np.int64)
    CACHE.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for name in args.models:
        start = time.perf_counter()
        source = manifests[name]
        path = paths[name]
        expected = dict(source['file_sha256'])
        if name == 'distilgpt2':
            expected['tokenizer_config.json'] = '5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f'
        checks = {filename: file_sha(path / filename) for filename in expected}
        if checks != expected:
            raise ValueError(f'{name} model files differ from their pinned hashes')
        device = args.device
        torch.cuda.reset_peak_memory_stats()
        model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=torch.float32,
                    device_map={'':device}, low_cpu_mem_usage=True, attn_implementation='eager').eval()
        rows, labels = [], []
        with torch.inference_mode():
            idx = torch.tensor(positions-1, device=device)
            for key in keys:
                tokens = np.asarray(all_tokens[name][key], dtype=np.int64)
                ids = torch.tensor(tokens[:-1], device=device)[None,:]
                hidden = model.base_model(ids, use_cache=False).last_hidden_state[0,idx].contiguous()
                logits = model.get_output_embeddings()(hidden)
                if logits.dtype != torch.float32 or not logits.isfinite().all():
                    raise ValueError('Invalid clean logits')
                rows.append(logits.cpu().numpy())
                labels.append(tokens[positions])
        scores = np.stack(rows)
        panel = np.array([keys.index(k) for k in joint])
        np.savez(CACHE / f'joint-{name}.npz', scores=scores[panel,:2].reshape(-1,scores.shape[-1]),
                 article_id=np.repeat(joint, 2), position=np.tile(positions[:2], len(joint)))
        np.savez(CACHE / f'storage-{name}.npz', scores=scores, article_id=np.asarray(keys), position=positions,
                 target=np.asarray(labels))
        write_json(OUT / f'{name}-run.json', dict(protocol_lock=args.lock, name=name, model=source['model'],
             revision=source.get('model_revision',source.get('revision')), model_files_sha256=checks,
             corpus_sha256=CORPUS, articles=len(corpus), eligible=len(keys), exclusions=sorted(set(corpus)-set(keys)),
             article_ids_sha256=digest('\n'.join(keys).encode()), token_sequences_sha256=digest(json.dumps(
                 [all_tokens[name][k] for k in keys],separators=(',',':')).encode()),
             joint_scores_sha256=digest(scores[panel,:2].tobytes()), clean_scores_sha256=digest(scores.tobytes()),
             parameters=sum(p.numel() for p in model.parameters()), vocabulary=scores.shape[-1], positions=positions.tolist(),
             dtype='float32', tf32=False, backbone_device=device, torch=str(torch.__version__),
             cuda=torch.version.cuda, transformers=transformers.__version__, numpy=np.__version__,
             device=torch.cuda.get_device_name(), peak_gpu_allocated=torch.cuda.max_memory_allocated(),
             inference_and_io_seconds=time.perf_counter()-start))
        print(name, len(keys), 'articles;', CACHE / f'joint-{name}.npz', flush=True)
        del model, rows, scores, hidden, logits
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'articles':
        sys.stdout.buffer.write(json.dumps(articles(Path(sys.argv[2])),ensure_ascii=True).encode('ascii'))
    else:
        ap = argparse.ArgumentParser(description=__doc__)
        ap.add_argument('--lock', required=True)
        ap.add_argument('--parquet', type=Path, required=True)
        ap.add_argument('--parquet-python', default=sys.executable)
        for key in MANIFESTS:
            ap.add_argument('--'+key, type=Path, required=True)
        ap.add_argument('--models', choices=MANIFESTS, nargs='+', default=list(MANIFESTS))
        ap.add_argument('--device', choices=['cuda','cpu'], default='cuda')
        run(ap.parse_args())
