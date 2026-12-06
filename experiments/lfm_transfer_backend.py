"""Cross-backend document-paired comparisons for the separately frozen LFM2 CPU replication."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from lfm_transfer import POSITIONS
from lfm_transfer_bootstrap import SEED, THRESHOLD, interval
from lfm_transfer_collect import CPU_LOCK, LOCK, NAMES, SHAPE
from rank_hidden_control import logsoftmax,write_csv
from rank_native_gguf import digest_file


def load(path):
    return json.loads(path.read_bytes())


def run(repo):
    gout=repo/'results/lfm-transfer'
    cout=repo/'results/lfm-transfer-cpu'
    manifests=[load(d/'manifest.json') for d in (gout,cout)]
    if ([m['preregistration'] for m in manifests]!=[LOCK,CPU_LOCK] or
            manifests[0]['panel_sha256']!=manifests[1]['panel_sha256'] or
            (gout/'panel.json').read_bytes()!=(cout/'panel.json').read_bytes()):
        raise ValueError('Mismatched protocol or prefix panel')
    panel=load(gout/'panel.json')
    targets=np.array([r['target'] for r in panel])
    keys=['vulkan','cpu']
    t={}
    graphs=[repo/'build/lfm-transfer',repo/'build/lfm-transfer-cpu']
    rows=[]
    scores=np.empty((2,len(panel),16),dtype=np.float64)
    for index,name in enumerate(NAMES):
        zs=[]
        audits=[m['variants'][name] for m in manifests]
        if audits[0]['gguf_sha256']!=audits[1]['gguf_sha256']:
            raise ValueError(f'GGUF mismatch: {name}')
        for b,(g,audit) in enumerate(zip(graphs,audits)):
            p=g/audit['logits']['file']
            if digest_file(p)!=audit['logits']['sha256']:
                raise ValueError(f'Native stream mismatch: {name}')
            z=np.load(p,mmap_mode='r')
            if z.shape!=SHAPE:
                raise ValueError(f'Native stream dimensions: {name}')
            zs.append(z)
            if name=='teacher':
                t[b]=z
        for first in range(0,len(panel),8):
            s=slice(first,first+8)
            gpu,host=[logsoftmax(z[s]) for z in zs]
            source=[logsoftmax(t[b][s]) for b in range(2)]
            kl0=np.sum(np.exp(source[0])*(source[0]-gpu),axis=1)
            kl1=np.sum(np.exp(source[1])*(source[1]-host),axis=1)
            if index>=2:
                scores[0,s,index-2]=kl0
                scores[1,s,index-2]=kl1
            cpugpu=np.sum(np.exp(host)*(host-gpu),axis=1)
            gpucpu=np.sum(np.exp(gpu)*(gpu-host),axis=1)
            for j,r in enumerate(panel[s]):
                i=first+j
                target=targets[i]
                rows.append(dict(model=name,doc=r['doc'],position=r['position'],target=int(target),
                         cpu_to_vulkan_kl=float(cpugpu[j]),vulkan_to_cpu_kl=float(gpucpu[j]),
                         max_absolute_logit=float(np.max(abs(zs[0][i]-zs[1][i]))),
                         cpu_target_nll=float(-host[j,target]),vulkan_target_nll=float(-gpu[j,target]),
                         cpu_teacher_to_model_kl=float(kl1[j]),vulkan_teacher_to_model_kl=float(kl0[j]),
                         cpu_argmax=int(np.argmax(host[j])),vulkan_argmax=int(np.argmax(gpu[j]))))
    write_csv(cout/'cross-backend-rows.csv',rows)
    grouped=[]
    for name in NAMES:
        for p in (0,*POSITIONS):
            group=[r for r in rows if r['model']==name and (not p or r['position']==p)]
            result=dict(model=name,position='all' if p==0 else p,rows=len(group))
            for k in ('cpu_to_vulkan_kl','vulkan_to_cpu_kl','cpu_target_nll','vulkan_target_nll',
                      'cpu_teacher_to_model_kl','vulkan_teacher_to_model_kl'):
                result[k]=float(np.mean([r[k] for r in group]))
            result['argmax_agreement']=sum(r['cpu_argmax']==r['vulkan_argmax'] for r in group)
            result['max_absolute_logit']=max(r['max_absolute_logit'] for r in group)
            grouped.append(result)
    write_csv(cout/'cross-backend-by-position.csv',grouped)
    draw=np.random.Generator(np.random.PCG64(SEED)).integers(0,48,size=(10000,48),dtype=np.int64)
    freq=np.stack([np.bincount(ids,minlength=48) for ids in draw])
    pairs=[]
    summary={}
    clusters=scores.reshape(2,48,4,16)
    for kind,block in [('four_positions',clusters.mean(axis=2)),('endpoint_512',clusters[:,:,3])]:
        mean=block.mean(axis=1)
        boot=freq@block/48
        a,b=mean.argmin(axis=1)
        group=[]
        for i,j in combinations(range(16),2):
            gap=mean[:,i]-mean[:,j]
            bgap=boot[:,:,i]-boot[:,:,j]
            rec=dict(panel=kind,a=i,b=j)
            for ix,key in enumerate(keys):
                rec[f'{key}_gap']=float(gap[ix])
                rec[f'{key}_lo'],rec[f'{key}_hi']=interval(bgap[ix])
            rec.update(reversal=int(gap[0]*gap[1]<0),cpu_material_reversal=int(gap[0]*gap[1]<0 and abs(gap[1])>=THRESHOLD),
                       interaction=float(gap[1]-gap[0]))
            rec['interaction_lo'],rec['interaction_hi']=interval(bgap[1]-bgap[0])
            group.append(rec)
        pairs.extend(group)
        dv=mean[0,b]-mean[0,a]
        dc=mean[1,a]-mean[1,b]
        bw=boot.argmin(axis=2)
        errors=np.arange(len(draw))
        reselected_cpu=boot[1,errors,bw[0]]-boot[1,errors,bw[1]]
        summary[kind]=dict(vulkan_best=int(a),cpu_best=int(b),pair_count=len(group),
              reversals=sum(r['reversal'] for r in group),cpu_material_reversals=sum(r['cpu_material_reversal'] for r in group),
              cpu_winner_regret_on_vulkan=float(dv),cpu_winner_regret_on_vulkan_paired_ci=interval(boot[0,:,b]-boot[0,:,a]),
              vulkan_winner_regret_on_cpu=float(dc),vulkan_winner_regret_on_cpu_paired_ci=interval(boot[1,:,a]-boot[1,:,b]),
              boot_different_dense_argmins=int(np.sum(bw[0]!=bw[1])),
              bootstrap_reselect_vulkan_on_cpu_regret_ci=interval(reselected_cpu),
              prediction_at_least_one_cpu_material_reversal=any(r['cpu_material_reversal'] for r in group),
              prediction_vulkan_choice_cpu_regret_ge_margin=bool(dc>=THRESHOLD))
    write_csv(cout/'cross-backend-pairs.csv',pairs)
    receipt=dict(lock=CPU_LOCK,paired_bootstrap_documents=48,draws=len(draw),seed=SEED,
                 interval_scope='marginal paired percentile intervals; observed winners selected on these data',
                 panels=summary,streams_checked=len(NAMES)*2,same_gguf_and_panel=True)
    (cout/'cross-backend.json').write_bytes((json.dumps(receipt,indent=2,sort_keys=True)+'\n').encode())
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repository',type=Path,default=Path('.'))
    run(p.parse_args().repository.resolve())
