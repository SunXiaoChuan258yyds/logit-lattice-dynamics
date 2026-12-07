"""Recover the pinned local archive and rebuild the fixed three SmolLM2 streams."""
from pathlib import Path
import hashlib
import os
import json
import shutil
import sys
from zipfile import ZipFile

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = next(x for x in [OUT, *OUT.parents, Path.cwd()] if (x/'experiments/market_score.py').is_file())
sys.path.insert(0, str(ROOT/'experiments'))
from rank_native_gguf import digest_file
from rank_hidden_control import Projection


def expand(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def run():
    target = Path(os.environ.get('LOGIT_SHARED_INPUTS',OUT/'inputs'))
    target.mkdir(exist_ok=True)
    cache = Path(os.environ.get('LOGIT_CAPTURE_BUILD',ROOT/'build'))/'native-ranking'
    layer = ROOT/'results/layer-selection'
    archive = Path(os.environ.get('LOGIT_RANKING_ARCHIVE',Path.home()/'Downloads/logit-cache-ranking-20261206/ranking-research.zip'))
    m = json.loads((layer/'manifest.json').read_bytes())
    ew = json.loads((ROOT/'results/candidate-ranking/manifest.json').read_bytes())
    expected = {m['teacher_head']['file']:m['weight_sha256'], **{ew['outputs']['teacher'][k]:ew['outputs']['teacher'][k+'_sha256'] for k in ('scores','hidden')}}
    with ZipFile(archive) as src:
        for file, sha in expected.items():
            p=target/file
            if not p.exists():
                with src.open('project/build/native-ranking/'+file) as f,p.open('wb') as out:
                    shutil.copyfileobj(f,out)
            assert digest_file(p) == sha
    for name in ['teacher','layer26','layer08']:
        p = target/('wiki-'+name+'.npy')
        spec = m['variants'][name]
        bits_path = layer/spec['file']
        assert digest_file(bits_path) == spec['hidden_sha256']
        if not p.exists():
            kernel=Projection((cache/'llama-bin').resolve(), target/m['teacher_head']['file'],m['teacher_head'])
            batches=[]
            try:
                bits = np.load(bits_path)
                for first in range(0,len(bits),kernel.batch):
                    h=expand(bits[first:first+kernel.batch])
                    padded=np.zeros((kernel.batch,kernel.d), np.float32)
                    padded[:len(h)] = h
                    batches.append(kernel(padded)[:len(h)].copy())
            finally:
                kernel.close()
            np.save(p,np.concatenate(batches))
        arr=np.load(p,mmap_mode='r')
        assert hashlib.sha256(memoryview(arr).cast('B')).hexdigest() == spec['native_sha256']
        print(name, arr.shape, spec['native_sha256'],flush=True)


if __name__=='__main__':
    run()
