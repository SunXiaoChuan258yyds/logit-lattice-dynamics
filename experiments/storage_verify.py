"""Independent scalar-policy replay and optional CPU decoding checks on clean scores."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from storage_logits import CACHE, MANIFESTS, OUT, write_json


def check_decisions(summary):
    totals = {}
    for model in MANIFESTS:
        with gzip.open(OUT/f'{model}-rows.csv.gz','rt',encoding='utf8') as stream:
            by_row = {}
            for record in csv.DictReader(stream):
                by_row.setdefault((record['article_id'],int(record['position'])),[]).append(record)
        totals[model] = len(by_row)
        table = summary['models'][model]['budgets']
        for budget,cell in table.items():
            for name,entry in cell['policies'].items():
                choices = []
                for candidates in by_row.values():
                    accepted = []
                    for c in candidates:
                        value = float(c['kl' if name=='oracle' else name])
                        guard = 1e-10 if value and name in ('scan','tangent','range','taylor') else 0
                        if value+guard <= float(budget):
                            accepted.append(c)
                    choices.append(min(accepted,key=lambda c:int(c['nbytes'])))
                assert len(choices) == entry['n_over_budget']+sum(float(c['kl'])<=float(budget) for c in choices)
                for field,key in [('bits_per_logit',None),('forward_kl','kl'),('target_excess','hard')]:
                    values = [float(c[key]) if key else 8*int(c['nbytes'])/int(c['vocabulary']) for c in choices]
                    assert abs(sum(values)/len(values)-entry[field]['mean']) < 2e-12
                assert all(v==sum(c['format']==f for c in choices) for f,v in entry['formats'].items())
    return totals


def corrected_scale(s):
    nearest = np.float32(s)
    return float(np.nextafter(nearest,np.float32(np.inf)) if float(nearest) < s else nearest)


def decode(y, name):
    if name == 'bf16':
        binary = y.astype(np.float32).view(np.uint32)
        rounded = ((binary+0x7fff+((binary>>16)&1))>>16)<<16
        return rounded.view(np.float32).astype(float)
    if name == 'e4m3fn':
        # Enumerate distinct nonnegative finite magnitudes from the format bit fields.
        codes = np.arange(127)
        exponent, mantissa = codes//8,codes%8
        grid = np.where(exponent==0,mantissa/512., (1+mantissa/8.)*2.**(exponent-7))
        scale = 2.**np.ceil(np.log2(np.abs(y).max()/448)) if np.any(y) else 1.
        values = np.abs(y)/scale
        hi = np.searchsorted(grid,values).clip(0,126)
        lo = (hi-1).clip(0)
        dif = (values-grid[lo])-(grid[hi]-values)
        idx = np.where((dif>0)|((dif==0)&(lo%2==1)),hi,lo)
        return np.copysign(scale*grid[idx],y)
    if name == 'i8':
        step = corrected_scale(np.abs(y).max()/127)
        return np.rint(y/(step or 1)).clip(-127,127)*step
    values = []
    for i in range(0,len(y),64):
        s = y[i:i+64]
        step = corrected_scale((s.max()-s.min())/15)
        values.append(s.min()+step*np.rint((s-s.min())/(step or 1.)).clip(0,15))
    return np.concatenate(values)


def check_encodings():
    audit = {}
    for model in MANIFESTS:
        data = np.load(CACHE/f'storage-{model}.npz',allow_pickle=False)
        ids, scores, targets = data['article_id'],data['scores'],data['target']
        pairs = [(i,j) for i in [0,len(ids)//2,len(ids)-1] for j in [0,4,9,15]]
        selected = {(ids[i],int(data['position'][j])):(i,j) for i,j in pairs}
        worst = {'kl':0.,'hard':0.}
        with gzip.open(OUT/f'{model}-rows.csv.gz','rt',encoding='utf8') as stream:
            seen = 0
            for row in csv.DictReader(stream):
                key = (row['article_id'],int(row['position']))
                if key not in selected:
                    continue
                i,j = selected[key]
                z = scores[i,j].astype(float)
                lp = z-np.logaddexp.reduce(z)
                p = np.exp(z-z.max())
                p /= p.sum()
                a = float(np.float32(np.sum(p*z)))
                y = (z-a).astype(np.float32).astype(float)
                observed = z if row['format']=='f32' else decode(y,row['format'])
                lq = observed-np.logaddexp.reduce(observed)
                diff = lp-lq
                actual = {'kl':p @ diff,'hard':diff[targets[i,j]]}
                for field in actual:
                    worst[field] = max(worst[field],abs(actual[field]-float(row[field])))
                seen += 1
        assert seen==len(pairs)*5 and max(worst.values()) < 2e-11
        audit[model] = {'article_positions':len(pairs),'format_rows':seen,'max_absolute_error_nat':worst}
    return audit


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--summary',type=Path,default=OUT/'summary.json')
    ap.add_argument('--check-cached-logits',action='store_true')
    ap.add_argument('--out',type=Path)
    args = ap.parse_args()
    result = {'policy_rows':check_decisions(json.loads(args.summary.read_text(encoding='utf8')))}
    if args.check_cached_logits:
        result['independent_decoding'] = check_encodings()
    if args.out:
        write_json(args.out,result)
    print(json.dumps(result,indent=2))
