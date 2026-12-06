"""Post-hoc byte-matched head designs on the original two frozen panels."""
import argparse
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from adaptive_head import BUDGET, GRID, Format, decode, log_probs, prepare, simultaneous_radius
from adaptive_head_numerics import enclose, U
from transfer_packets import rows_lfm, rows_qwen

ROOT = Path(__file__).resolve().parents[1]
NSEED = 32


def table(file, rows):
    with file.open('w', newline='', encoding='utf8') as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def audit_row(p, z, pairs, w):
    """Analytic conditional variance of the FP32 head comparator and flat tails."""
    ids=np.argsort(-p,kind='stable')[:256]
    mask=np.ones(len(p),dtype=bool)
    mask[ids]=False
    tail=p[mask]
    n=(BUDGET-4-256*(w+4))//w
    head=p[ids].astype('f4')
    down=np.where(head.astype(float)>p[ids],np.nextafter(head,np.float32(0)),head)
    a,b=pairs.T
    def var(v,m):
        if m==0:
            return np.zeros(len(a))
        mass=float(v.sum())
        if mass==0:
            return np.zeros(len(a))
        wt=v/mass
        x=z-z[:1]
        x=x-(x@wt)[:,None]
        cov=(x*wt)@x.T
        return mass**2/m*(cov[a,a]+cov[b,b]-2*cov[a,b])
    exact_tail=p.copy()
    exact_tail[ids]=0
    stats={'head_tail':var(exact_tail,n), 'teacher_iid':var(p,BUDGET//w)}
    for name,c in [('median',np.median(tail)),('mean',tail.mean())]:
        base=np.full(len(p),float(np.float32(c)))
        base[ids]=down
        plus=np.maximum(p-base,0)
        minus=np.maximum(base-p,0)
        u=float(plus.sum())
        v=float(minus.sum())
        count=(BUDGET-8-256*(w+4))//w
        ud=float(np.float32(u));vd=max(0.,ud+base.sum()-1)
        if v==0:
            nminus=0
        elif u==0:
            nminus=count
        else:
            trial=int(count*vd/(ud+vd))
            trial=np.unique(np.clip([trial,trial+1],1,count-1))
            nminus=int(trial[np.argmin(ud*ud/(count-trial)+vd*vd/trial)])
        stats[name]=var(plus,count-nminus)+var(minus,nminus)
    return stats


def run(mode,outdir):
    if mode=='qwen':
        source=rows_qwen(ROOT/'build/qwen-public-transfer'); n,c,domain=640,2,2
    else:
        cache='lfm-transfer-cpu' if mode=='lfm-cpu' else 'lfm-transfer'
        source=rows_lfm(ROOT/'build'/cache);n,c,domain=192,16,1
    outdir.mkdir(parents=True,exist_ok=True)
    pairs=np.array(list(combinations(range(c),2)))
    methods=[('adaptive16',16,None),('fixed16',16,256),('adaptive32',32,None),('relative16',16,None)]
    stats={name:[] for name,_,_ in methods}
    variances={}
    scores={name:np.zeros((NSEED,c)) for name,_,_ in methods}
    buffers={name:bytearray() for name,_,_ in methods}
    truth=np.zeros(c); spans=[]; tvs=[]
    rows=[]
    for i,(meta,z,q,_) in enumerate(source):
        lp=log_probs(z);p=np.exp(lp);cq=log_probs(q)
        truth-=cq@p
        width=np.array([np.ptp(q[b].astype(float)-q[a].astype(float)) for a,b in pairs])
        # Each binary32 contrast subtraction is in binary64. Outward slack on both extrema.
        scale=max(1.,float(np.max(np.abs(q))))
        width=np.nextafter(width+8*U*scale,np.inf)
        spans.append(width)
        cand=np.array([enclose(raw,observed_logp=obs)['log_error'] for raw,obs in zip(q,cq)])
        w=2 if len(p)<=65536 else 4
        for name,var in audit_row(p,q.astype(float),pairs,w).items():
            variances.setdefault(name,[]).append(var)
        for j,(name,bits,k) in enumerate(methods):
            fmt=Format(len(p),bits=bits,fixed_k=k)
            writer=prepare(p,fmt,criterion='relative' if name=='relative16' else 'absolute')
            masses=np.ldexp(writer.grid.astype(float),-52)
            if j==0:
                tvs.append(enclose(z,grid_p=masses)['tv'])
            # This external gate makes a single public TV limit sufficient for the reader.
            if tvs[-1]>1e-8 or np.max(np.abs(cq))>600 or cand.max()>1e-8:
                raise ArithmeticError("Native numerical profile exceeded")
            variances.setdefault(name,[]).append(writer.pair_variances(q,pairs))
            stats[name].append([len(writer.ids),writer.mass,writer.draws])
            for seed in range(NSEED):
                rng=np.random.default_rng(np.random.SeedSequence([20261207,639,domain,meta['physical'],j,seed]))
                payload=writer.encode(rng)
                rec=decode(payload,fmt)
                scores[name][seed]-=rec.expectation(cq)
                if seed==0:
                    buffers[name].extend(payload)
            rows.append(dict(row=i,source_row=meta['physical'],method=name,k=len(writer.ids),
                N=writer.draws,T=writer.mass,native_teacher_TV_upper=tvs[-1],candidate_log_error_upper=cand.max()))
        if (i+1)%64==0:
            print(mode,i+1,flush=True)
    if len(spans)!=n:
        raise ValueError('Incomplete panel')
    a,b=pairs.T;truth/=n;truegap=truth[a]-truth[b]
    intervals=[]; seedrows=[]
    result=dict(panel=mode,rows=n,candidates=c,pairs=len(a),budget=BUDGET,seeds=NSEED,
        status='exploratory',ideal_randomness='independent uniform integers; replay uses PCG64',
        scale='conditional root mean pair variance in nats per token; 32-seed scores are a separate statistic',
        max_native_teacher_TV_upper=max(tvs),max_native_candidate_log_error_upper=max(r['candidate_log_error_upper'] for r in rows),
        methods={})
    normalized_variance={name:np.asarray(x).sum(axis=0)/n**2 for name,x in variances.items()}
    for name,v in normalized_variance.items():
        result['methods'][name]=dict(conditional_pair_rms=float(np.sqrt(np.mean(v))))
        if name not in stats:
            continue
        st=np.array(stats[name]);m=scores[name]/n;gap=m[:,a]-m[:,b]
        error=gap-truegap;regret=truth[np.argmin(m,axis=1)]-truth.min()
        # All per-row gates are enforced above, so the reader can use the public allowances.
        rad=simultaneous_radius(np.full(n,1/n),st[:,1],st[:,2],np.asarray(spans),len(a),
            tv_error=1e-8,score_error=3e-8)
        witness=bytes(buffers[name])
        (outdir/(name+'-seed0.bin')).write_bytes(witness)
        check=np.abs(error[0])<=rad
        result['methods'][name].update(k_range=[int(st[:,0].min()),int(st[:,0].max())],
            median_k=float(np.median(st[:,0])),mean_T=float(st[:,1].mean()),median_N=float(np.median(st[:,2])),
            empirical_32seed_gap_rmse=float(np.sqrt(np.mean(error**2))),mean_regret=float(regret.mean()),
            worst_regret=float(regret.max()),correct_choice_rate=float(np.mean(np.argmin(m,axis=1)==truth.argmin())),
            seed0_decisive=int((np.abs(gap[0])>rad).sum()),seed0_covered=int(check.sum()),max_halfwidth=float(rad.max()),
            witness_sha256=hashlib.sha256(witness).hexdigest())
        for seed in range(NSEED):
            seedrows.append(dict(method=name,seed=seed,choice=int(m[seed].argmin()),regret=regret[seed],
                pair_rmse=np.sqrt(np.mean(error[seed]**2)),reversals=int((gap[seed]*truegap<0).sum())))
        for j,(ca,cb) in enumerate(pairs):
            intervals.append(dict(method=name,a=ca,b=cb,full_gap=truegap[j],seed0_gap=gap[0,j],
                halfwidth=rad[j],conditional_variance=v[j],covered=int(check[j])))
    table(outdir/'rows.csv',rows);table(outdir/'seed-results.csv',seedrows);table(outdir/'pair-bounds.csv',intervals)
    (outdir/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    np.savez_compressed(outdir/'row-variances.npz',pairs=pairs,**{k:np.asarray(v) for k,v in variances.items()})
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['lfm','lfm-cpu','qwen'])
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    run(args.mode,args.out or ROOT/'results'/('adaptive-head-'+args.mode))

