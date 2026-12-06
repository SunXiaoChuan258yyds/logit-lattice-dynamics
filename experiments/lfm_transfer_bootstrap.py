"""Pre-registered paired whole-article bootstrap for the LFM2 panel of sixteen upgrades."""
import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from rank_hidden_control import write_csv


SEED=20261207
READERS=('true_kl','k512','k8192','k32768')
THRESHOLD=1e-4


def interval(values):
    return [float(x) for x in np.quantile(values,[.025,.975],method='linear')]


def run(out,endpoint=False):
    with (out/'measurements.csv').open(encoding='utf8',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['variant'].startswith('upgrade-')]
    docs=sorted({r['doc'] for r in rows})
    keys={k:i for i,k in enumerate(docs)}
    panel=np.full((48,4,16,len(READERS)),np.nan)
    for r in rows:
        ix=(keys[r['doc']],(128,256,384,512).index(int(r['position'])),int(r['layer']))
        if np.isfinite(panel[ix]).any():
            raise ValueError('Duplicate observation')
        panel[ix]=[float(r[k]) for k in READERS]
    if len(docs)!=48 or not np.isfinite(panel).all():
        raise ValueError('Incomplete panel')
    cluster=panel[:,3] if endpoint else panel.mean(axis=1)
    average=cluster.mean(axis=0)
    rng=np.random.Generator(np.random.PCG64(SEED))
    draws=rng.integers(0,len(docs),(10000,len(docs)),dtype=np.int64)
    # Shared draws for every candidate, reader and all four positions.
    freq=np.array([np.bincount(ids,minlength=len(docs)) for ids in draws])
    bootstrap=(freq@cluster.reshape(len(docs),-1)/len(docs)).reshape(len(draws),16,len(READERS))
    selected=average.argmin(axis=0)
    boot_sel=bootstrap.argmin(axis=1)
    allpairs=[]
    decisions={}
    for c,reader in enumerate(READERS[1:],start=1):
        group=[]
        for a,b in combinations(range(16),2):
            gap=average[a]-average[b]
            boot_gap=bootstrap[:,a]-bootstrap[:,b]
            true,cached=gap[0],gap[c]
            low,high=interval(boot_gap[:,0])
            cl,ch=interval(boot_gap[:,c])
            el,eh=interval(boot_gap[:,c]-boot_gap[:,0])
            reversed_pair=(true*cached<0)
            row=dict(reader=reader,a=a,b=b,true_minus=true,cached_minus=cached,error=cached-true,
                     reversal=int(reversed_pair),material_reversal=int(reversed_pair and abs(true)>=THRESHOLD),
                     true_ci_low=low,true_ci_high=high,cached_ci_low=cl,cached_ci_high=ch,error_ci_low=el,error_ci_high=eh)
            group.append(row)
        allpairs.extend(group)
        best=int(selected[0])
        choice=int(selected[c])
        runner=int(np.argsort(average[:,0],kind='stable')[1])
        sample=np.arange(len(draws))
        boot_regret=bootstrap[sample,boot_sel[:,c],0]-bootstrap[sample,boot_sel[:,0],0]
        def fixed_pair(a,b):
            delta=bootstrap[:,a]-bootstrap[:,b]
            return dict(a=a,b=b,true=float(average[a,0]-average[b,0]),true_ci=interval(delta[:,0]),
                        cached=float(average[a,c]-average[b,c]),cached_ci=interval(delta[:,c]))
        errors=np.array([r['error'] for r in group])
        decisions[reader]=dict(true_best=best,chosen=choice,chosen_true_rank=int(np.argsort(average[:,0],kind='stable').tolist().index(choice))+1,
             regret=float(average[choice,0]-average[best,0]),pair_count=len(group),
             reversals=sum(r['reversal'] for r in group),material_reversals=sum(r['material_reversal'] for r in group),
             pair_gap_rmse=float(np.sqrt(np.mean(errors**2))),max_abs_gap_error=float(np.max(abs(errors))),
             fixed_selected_vs_dense_best=fixed_pair(choice,best),fixed_dense_best_vs_dense_runner_up=fixed_pair(best,runner),
             bootstrap_different_argmins=int(np.sum(boot_sel[:,c]!=boot_sel[:,0])),
             bootstrap_different_argmin_fraction=float(np.mean(boot_sel[:,c]!=boot_sel[:,0])),
             bootstrap_reselected_true_regret_ci=interval(boot_regret),
             bootstrap_chosen_frequency=np.bincount(boot_sel[:,c],minlength=16).tolist())
    stem='selection-endpoint-512' if endpoint else 'selection'
    write_csv(out/f'{stem}-pairs.csv',allpairs)
    write_csv(out/f'{stem}-bootstrap.csv',[dict(draw=i,**{k:int(boot_sel[i,j]) for j,k in enumerate(READERS)})
                                              for i in range(len(draws))])
    summary=dict(seed=SEED,rng='NumPy PCG64',draws=len(draws),articles=len(docs),positions_per_article=1 if endpoint else 4,
                 index_draws_i64le_sha256=hashlib.sha256(draws.astype('<i8').tobytes()).hexdigest(),
                 decisions=decisions,dense_bootstrap_chosen_frequency=np.bincount(boot_sel[:,0],minlength=16).tolist(),
                 interval='marginal 2.5% and 97.5% linear percentiles across paired document resamples; descriptive after selection',
                 panels={str(i):{reader:float(average[i,j]) for j,reader in enumerate(READERS)} for i in range(16)})
    (out/f'{stem}.json').write_bytes((json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+'\n').encode())
    print(json.dumps(decisions,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('results/lfm-transfer'))
    ap.add_argument('--endpoint',action='store_true')
    args=ap.parse_args()
    run(args.out,args.endpoint)
