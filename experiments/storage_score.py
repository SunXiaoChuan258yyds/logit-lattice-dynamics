"""Rebuild decisions and paired article intervals from public per-candidate records."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from storage_logits import MANIFESTS, OUT, file_sha, write_json

FORMATS = ('u4_64','e4m3fn','i8','bf16','f32')
POLICIES = ('scan','range','tangent','taylor','uniform','oracle')
CERTIFIED = {'scan','tangent','taylor','range'}
BUDGETS = (.01,.002,.03)
FIELDS = ('nbytes','vocabulary','kl','hard','lower','scan','range','tangent','taylor','uniform','radius_excess',
          'bound_excess','prep_ms','codec_ms','kl_ms','scan_ms','tangent_ms','range_ms')


def observations(model):
    path = OUT / f'{model}-rows.csv.gz'
    meta = json.loads((OUT / f'{model}-storage.json').read_text(encoding='utf8'))
    if file_sha(path) != meta['rows_sha256']:
        raise ValueError('Observation digest mismatch')
    by_key = {}
    with gzip.open(path,'rt',encoding='utf8',newline='') as stream:
        for row in csv.DictReader(stream):
            key = (row['article_id'],int(row['position']),row['format'])
            if key in by_key:
                raise ValueError('Repeated observation')
            by_key[key] = [float(row[k]) for k in FIELDS]
    documents = sorted({key[0] for key in by_key})
    n = len(documents)
    if len(by_key) != 16*n*len(FORMATS) or meta['rows'] != 16*n:
        raise ValueError('Incomplete article panel')
    data = np.array([[[by_key[doc,i,fmt] for fmt in FORMATS] for i in range(32,513,32)] for doc in documents])
    return documents,{key:data[:,:,:,index] for index,key in enumerate(FIELDS)}


def estimate(doc_values, draws):
    doc_values = np.asarray(doc_values,dtype=float)
    samples = doc_values[draws].mean(axis=1)
    lo,hi = np.quantile(samples,[.025,.975])
    return {'mean':float(doc_values.mean()),'lo':float(lo),'hi':float(hi)}


def summarize():
    result = {'budgets':list(BUDGETS),'models':{},'unit':'article', 'bootstrap_seed':20261206,'bootstrap_n':4000}
    panel = None
    for model in MANIFESTS:
        docs,x = observations(model)
        if panel is None:
            panel = docs
            draws = np.random.default_rng(20261206).integers(0,len(docs),size=(4000,len(docs)))
        if docs != panel:
            raise ValueError('Unpaired cross-model article population')
        model_result = dict(articles=len(docs),rows=len(docs)*16,budgets={},
                max_radius_excess=float(x['radius_excess'].max()),max_bound_excess=float(x['bound_excess'].max()))
        # All paths trial the same quantizer menu on the same clean logits. Shared softmax and
        # centering are excluded. Prep includes construction of both the grid and the radii.
        model_result['timing_ms_all_formats_per_row_median'] = {
            'scan':float(np.median((x['prep_ms']+x['scan_ms']).sum(axis=2))),
            'range':float(np.median((x['prep_ms']+x['range_ms']).sum(axis=2))),
            'tangent':float(np.median((x['prep_ms']+x['tangent_ms']).sum(axis=2))),
            'trial_encode_kl':float(np.median((x['prep_ms']+x['codec_ms']+x['kl_ms']).sum(axis=2)))}
        model_result['formats'] = {fmt:{k:float(x[k][:,:,j].mean()) for k in ('kl','hard','lower','scan','range','tangent','taylor','uniform')}
                                   for j,fmt in enumerate(FORMATS)}
        for budget in BUDGETS:
            selected = {}
            policies = {}
            scan_cost = None
            for policy in POLICIES:
                score = x['kl'] if policy == 'oracle' else x[policy]
                eligible = score + ((score > 0)*1e-10 if policy in CERTIFIED else 0) <= budget
                if not eligible.any(axis=2).all():
                    raise ValueError('Missing fallback')
                choice = np.where(eligible,x['nbytes'],np.inf).argmin(axis=2)
                def collect(values):
                    return np.take_along_axis(values,choice[:,:,None],axis=2)[:,:,0]
                bits = collect(8*x['nbytes']/x['vocabulary'])
                if policy == 'scan':
                    scan_cost = collect(x['nbytes'])
                kl = collect(x['kl'])
                fields = {'bits_per_logit':bits,'forward_kl':kl,'target_excess':collect(x['hard']),
                          'over_budget':kl > budget}
                stats = {key:estimate(values.mean(axis=1),draws) for key,values in fields.items()}
                stats['formats'] = {fmt:int(np.sum(choice == j)) for j,fmt in enumerate(FORMATS)}
                stats['n_over_budget'] = int(np.sum(kl > budget))
                if policy in CERTIFIED and stats['n_over_budget']:
                    raise ValueError(f'Certified budget breach for {model}, {budget}, {policy}')
                selected[policy] = bits.mean(axis=1)
                policies[policy] = stats
            contrasts = {f'{policy}_minus_scan_bits':estimate(values-selected['scan'],draws)
                         for policy,values in selected.items() if policy != 'scan'}
            # A feasible signed vertex over budget rules a format out for the error box.
            # This extra bracket checks optimality within the menu independently of P1/P2.
            best_possible = np.where(x['lower']-1e-10 <= budget,x['nbytes'],np.inf).min(axis=2)
            if np.any(scan_cost < best_possible):
                raise ValueError('Inverted robust storage bracket')
            extra = (scan_cost-best_possible)*8/x['vocabulary'][:,:,0]
            robust_bracket = {'n_minimum_cost_certified':int(np.sum(best_possible == scan_cost)),
                              'n_rows':int(best_possible.size),'excess_bits_upper':estimate(extra.mean(axis=1),draws)}
            model_result['budgets'][str(budget)] = dict(policies=policies,contrasts=contrasts,
                                                       descriptive_robust_bracket=robust_bracket)
        result['models'][model] = model_result
    primary = [m['budgets']['0.01']['contrasts'] for m in result['models'].values()]
    result['predictions'] = dict(P1=sum(c['range_minus_scan_bits']['mean']>=.25 for c in primary)>=2,
                                 P2=all(c['tangent_minus_scan_bits']['mean']<=.1 for c in primary))
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=OUT/'summary.json')
    args = ap.parse_args()
    write_json(args.out,summarize())
    print(args.out)
