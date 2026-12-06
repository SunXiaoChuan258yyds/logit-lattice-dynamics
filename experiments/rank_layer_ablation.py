"""Exploratory factorial decomposition of the sparse consumer on the full layer grid."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from rank_consumer import cached_kld_rows, encode_teacher
from rank_hidden_control import Projection, logsoftmax, write_csv
from rank_layer_collect import FORMATS, LOCK, hash_array, replay
from rank_native_gguf import digest_file, inspect


def reconstruct(cache,release,manifest,name):
    head=manifest['teacher_head']
    data=manifest['variants'][name]
    hidden=release/data['file']
    if digest_file(hidden)!=data['hidden_sha256']:
        raise ValueError(f'Hidden file mismatch for {name}')
    op=Projection(cache/'llama-bin',cache/head['file'],head)
    try:
        scores=replay(op,np.load(hidden,allow_pickle=False))
    finally:
        op.close()
    if hash_array(scores)!=data['native_sha256']:
        raise ValueError(f'Native score mismatch for {name}')
    return scores


class SparseRows:
    def __init__(self, teacher, lp, k):
        self.ids,stored=encode_teacher(teacher,k)
        self.stored=stored.astype(np.float64)
        self.headlog=np.take_along_axis(lp,self.ids,axis=1)
        self.head=np.exp(self.headlog)
        self.bhead=np.exp(self.stored)
        self.m=lp.shape[1]-k
        # Direct tail sum avoids cancellation near a retained mass of one.
        pt=np.exp(lp)
        np.put_along_axis(pt,self.ids,0.,axis=1)
        self.tail=pt.sum(axis=1)
        head_log_mass=np.log(self.bhead.sum(axis=1))
        self.guarded=head_log_mass>-1e-7
        self.btail=-np.expm1(np.minimum(head_log_mass,-1e-7))
        # Also track the pinned FP32 log-sum and residual independently of FP64 arithmetic.
        max_lp=stored.max(axis=1,keepdims=True)
        log_mass32=(max_lp+np.log(np.exp(stored-max_lp).sum(axis=1,keepdims=True)))[:,0]
        self.btail32=(-np.expm1(np.minimum(log_mass32,np.float32(-1e-7)))).astype(np.float64)
        self.total=self.bhead.sum(axis=1)+self.btail

    def evaluate(self,s,student,lpq,truth):
        hq=np.take_along_axis(lpq,self.ids[s],axis=1)
        exact_h=(self.head[s]*(self.headlog[s]-hq)).sum(axis=1)
        bf_h=(self.bhead[s]*(self.stored[s]-hq)).sum(axis=1)
        tail=self.tail[s]
        avg_t=(np.sum(lpq,axis=1)-np.sum(hq,axis=1))/self.m
        def uniform(mass):
            return mass*(np.log(mass/self.m)-avg_t)
        def conditional(mass):
            return mass*((truth-exact_h)/tail+np.log(mass/tail))
        bm=self.btail[s]
        bm32=self.btail32[s]
        scores=dict(true_conditional=truth,exact_uniform=exact_h+uniform(tail),
                    rounded_conditional=bf_h+conditional(bm),rounded_uniform=bf_h+uniform(bm),
                    rounded_conditional_mass32=bf_h+conditional(bm32),rounded_uniform_mass32=bf_h+uniform(bm32))
        ref=cached_kld_rows(self.ids[s],self.stored[s],student,student.shape[1],dtype=np.float64)
        if np.max(abs(ref-scores['rounded_uniform']))>1e-10:
            raise ArithmeticError('Factorial uniform-BF16 cell disagrees with the high-precision source replay')
        return scores


def summarize(rows):
    result={}
    methods=('true_conditional','exact_uniform','rounded_conditional','rounded_uniform','source32',
             'rounded_conditional_mass32','rounded_uniform_mass32')
    for k in FORMATS:
        subset=[r for r in rows if r['k']==k]
        means={key:np.array([np.mean([r[key] for r in subset if r['layer']==i]) for i in range(30)]) for key in methods}
        truth=means['true_conditional']
        best=np.argmin(truth)
        methods_result={}
        pairs=list(itertools.combinations(range(30),2))
        for name,current in means.items():
            reversals=[(i,j) for i,j in pairs if (truth[i]-truth[j])*(current[i]-current[j])<0]
            chosen=int(np.argmin(current))
            methods_result[name]=dict(best=chosen,regret=float(truth[chosen]-truth[best]),reversals=len(reversals),
                                      material_reversals=sum(int(abs(truth[i]-truth[j])>=.0001) for i,j in reversals),
                                      clipped_rows=sum(int(r['raw_'+name]<0) for r in subset))
        overlap={key:{'all':0,'material':0} for key in ('uniform_only','rounding_only','both','neither')}
        for i,j in pairs:
            gap=truth[i]-truth[j]
            def flips(key):
                return gap*(means[key][i]-means[key][j])<0
            if flips('source32'):
                group={ (True,False):'uniform_only',(False,True):'rounding_only',
                        (True,True):'both',(False,False):'neither'}[flips('exact_uniform'),flips('rounded_conditional')]
                overlap[group]['all']+=1
                overlap[group]['material']+=int(abs(gap)>=.0001)
        result[str(k)]=dict(methods=methods_result,
            source_reversals_by_individual_transform=overlap,
            max_row_error_fp32_vs_rounded_uniform=max(abs(r['source32']-r['rounded_uniform']) for r in subset),
            max_mean_error_fp32_vs_rounded_uniform=float(np.max(abs(means['source32']-means['rounded_uniform']))),
            source32_vs_rounded_uniform_pair_disagreements=sum(int((means['source32'][i]-means['source32'][j])*(means['rounded_uniform'][i]-means['rounded_uniform'][j])<0) for i,j in pairs))
    return result


def run(cache,release):
    cache,release=cache.resolve(),release.resolve()
    manifest=json.loads((release/'manifest.json').read_text('utf8'))
    panel=json.loads((release/'panel.json').read_text('utf8'))
    source=cache/manifest['teacher_head']['file']
    if manifest['lock']!=LOCK or digest_file(source)!=manifest['weight_sha256'] or inspect(source)!=manifest['teacher_head']:
        raise ValueError('Reference provenance mismatch')
    with (release/'measurements.csv').open(encoding='utf8',newline='') as f:
        measurements={(int(r['layer']),r['doc'],int(r['position'])):r for r in csv.DictReader(f)}
    zt=reconstruct(cache,release,manifest,'teacher')
    lp=logsoftmax(zt)
    p=np.exp(lp)
    factors={k:SparseRows(zt,lp,k) for k in FORMATS}
    diagnostics={str(k):dict(rows_guarded=int(f.guarded.sum()),min_effective_mass=float(f.total.min()),
                             max_effective_mass=float(f.total.max()),max_tail_mass32_difference=float(np.max(abs(f.btail32-f.btail))))
                 for k,f in factors.items()}
    rows=[]
    for layer in range(30):
        student=reconstruct(cache,release,manifest,f'layer{layer:02d}')
        for start in range(0,len(zt),16):
            s=slice(start,start+16)
            lq=logsoftmax(student[s])
            truth=(p[s]*(lp[s]-lq)).sum(axis=1)
            for k,f in factors.items():
                variants=f.evaluate(s,student[s],lq,truth)
                for j,row in enumerate(panel[s]):
                    measured=measurements[(layer,row['doc'],row['position'])]
                    if abs(truth[j]-float(measured['true_kl']))>1e-12:
                        raise ArithmeticError('Full-KL score differs from the locked measurement')
                    obs=dict(doc=row['doc'],position=row['position'],layer=layer,k=k)
                    for name,vals in variants.items():
                        obs['raw_'+name]=float(vals[j])
                        obs[name]=max(float(vals[j]),0.)
                    obs['source32']=float(measured[f'k{k}'])
                    obs['raw_source32']=float(measured[f'raw{k}'])
                    rows.append(obs)
        print(f'Ablations completed layer {layer:02d}',flush=True)
    write_csv(release/'ablation.csv',rows)
    summary=dict(status='Exploratory control requested before the investigators inspected the complete WikiText rankings. The original preregistration did not specify this analysis.',
                 rows=len(rows),unique_prefixes=len(panel),candidates=30,diagnostics=diagnostics,
                 comparisons=summarize(rows),table_sha256=digest_file(release/'ablation.csv'))
    (release/'ablation-summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n',encoding='utf8')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--cache',type=Path,default=Path('build/native-ranking'))
    a.add_argument('--release',type=Path,default=Path('results/layer-selection'))
    x=a.parse_args()
    run(x.cache,x.release)
