"""Rebuild every released WikiText logit stream and score from compact BF16 row files."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rank_hidden_control import Projection
from rank_layer_collect import FORMATS, LOCK, Scores, hash_array, replay
from rank_native_gguf import digest_file, inspect


def verify(cache,release):
    cache,release=cache.resolve(),release.resolve()
    m=json.loads((release/'manifest.json').read_text('utf8'))
    if m['lock']!=LOCK or set(m['variants'])!={'teacher',*(f'layer{i:02d}' for i in range(30))}:
        raise ValueError('Incorrect manifest or incomplete 30-layer grid')
    source=cache/m['teacher_head']['file']
    if digest_file(source)!=m['weight_sha256'] or inspect(source)!=m['teacher_head']:
        raise ValueError('Reference head mismatch')
    with (release/'measurements.csv').open(encoding='utf8',newline='') as f:
        records=list(csv.DictReader(f))
    rowkey=lambda r:(int(r['layer']),r['doc'],int(r['position']))
    reference={rowkey(r):r for r in records}
    panel=json.loads((release/'panel.json').read_text('utf8'))
    if (len(reference)!=len(records) or len(records)!=236*30 or len(panel)!=236 or
            len({p['doc'] for p in panel})!=59):
        raise ValueError('Incomplete or duplicate measurements')
    max_error=0.
    independent_error=0.
    for layer in range(-1,30):
        name='teacher' if layer<0 else f'layer{layer:02d}'
        data=m['variants'][name]
        path=release/data['file']
        if digest_file(path)!=data['hidden_sha256']:
            raise ValueError(f'Unexpected hidden payload for {name}')
        kernel=Projection(cache/'llama-bin',source,m['teacher_head'])
        try:
            logits=replay(kernel,np.load(path,allow_pickle=False))
        finally:
            kernel.close()
        if hash_array(logits)!=data['native_sha256'] or data['replay_sha256']!=data['native_sha256']:
            raise ArithmeticError(f'Logit digest failed: {name}')
        if layer<0:
            teacher_logits=logits
            scorer=Scores(logits)
            continue
        # Independent identity using only a logit displacement and teacher masses.
        # KL(p || q) = log E_p exp(z_q-z_p) - E_p (z_q-z_p).
        independent=[]
        for start in range(0,len(panel),8):
            s=slice(start,start+8)
            diff=logits[s].astype(np.float64)-teacher_logits[s]
            p=scorer.p[s]
            value=np.log1p(np.sum(p*np.expm1(diff),axis=1))-np.sum(p*diff,axis=1)
            independent.extend(value.tolist())
        for i,row in enumerate(scorer.measure(logits,panel,layer)):
            stored=reference[rowkey(row)]
            independent_error=max(independent_error,abs(independent[i]-float(stored['true_kl'])))
            for col in ['true_kl',*(f'{label}{k}' for k in FORMATS for label in ['k','floor','raw'])]:
                residual=abs(float(stored[col])-row[col])
                if residual>1e-12:
                    raise ArithmeticError(f'Score mismatch: {rowkey(row)}, {col}')
                max_error=max(max_error,residual)
    if independent_error>1e-11:
        raise ArithmeticError(f'Independent full-KL discrepancy: {independent_error}')
    return dict(native_streams_verified=31, rows_per_stream=236,vocabulary=49152,
                full_and_three_cache_measurements_verified=7080,maximum_absolute_score_error=max_error,
                maximum_independent_full_kl_error=independent_error)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=Path('build/native-ranking'))
    p.add_argument('--release',type=Path,default=Path('results/layer-selection'))
    p.add_argument('--receipt',type=Path)
    a=p.parse_args()
    report=json.dumps(verify(a.cache,a.release),indent=2,sort_keys=True)+'\n'
    if a.receipt:
        a.receipt.write_text(report,encoding='utf8')
    print(report)
