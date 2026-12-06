"""Three equal-total-byte IID residual-sampling formats for the transfer panels."""
import argparse
from contextlib import ExitStack
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from adaptive_head import BUDGET, GRID, Format, lattice, log_probs, prepare, sample_ids
from adaptive_head_numerics import enclose
from rank_hidden_control import write_csv
from rank_native_gguf import digest_file
from transfer_packets import ROOT, rows_lfm, rows_qwen
from variable_rate_format import HEAD, METHODS, Reader, allocate, head_bytes, head_size


SEEDS=32
LOCK='188e983da66acf72b9ba4a3ede800749153d0e79'
CONFIG={'lfm':('lfm-transfer',192,16,1),'lfm-cpu':('lfm-transfer-cpu',192,16,1),
        'qwen':('qwen-public-transfer',640,2,2),'qwen-holdout':('qwen-variable-holdout',160,2,2)}


def sources(mode,cache):
    if mode=='qwen-holdout':
        import variable_rate_holdout as outside
        fn=getattr(outside,'teacher_rows',None)
        def teacher():
            if fn is not None:
                yield from fn(cache)
            else:
                for meta,z,_,_ in outside.rows(cache):
                    yield meta,z
        return teacher,lambda:outside.rows(cache)
    if mode.startswith('lfm'):
        def teacher():
            panel=json.loads((cache/'panel.json').read_bytes())
            z=np.load(cache/'teacher-logits.npy',mmap_mode='r')
            for i,r in enumerate(panel):
                yield dict(doc=r['doc'],position=r['position'],physical=i),z[i]
        return teacher,lambda:rows_lfm(cache)
    def teacher():
        with (ROOT/'results/rank-public-transfer/ranges.csv').open(encoding='utf8',newline='') as f:
            ranges=sorted((r for r in csv.DictReader(f) if r['source']=='teacher'),
                          key=lambda r:(int(r['case']),int(r['first'])))
        for r in ranges:
            case,first=int(r['case']),int(r['first'])
            z=np.memmap(cache/r['path'],mode='r',dtype='<f4',shape=(8,248320))
            for j in range(8):
                yield dict(doc=case,position=first+j,physical=2048*case+first+j),z[j,:248077]
    return teacher,lambda:rows_qwen(cache)


def make_writer(z):
    return prepare(np.exp(log_probs(z)),Format(len(z),fixed_k=min(HEAD,len(z))))


def encode(teacher,meta,vocabs,counts,offsets,paths,domain,stratified=False):
    with ExitStack() as stack:
        files={k:[stack.enter_context(p.open('wb')) for p in paths[k]] for k in METHODS}
        for k in ('equal','variable'):
            index=np.array(offsets[k],dtype='<u4').tobytes()
            for f in files[k]:
                f.write(index)
        for i,(r,z) in enumerate(teacher()):
            if r!=meta[i] or len(z)!=vocabs[i]:
                raise ValueError('Teacher changed between encoding passes')
            writer=make_writer(z)
            head=head_bytes(writer)
            maxi=max(counts[k][i] for k in METHODS)
            for seed in range(SEEDS):
                # Fixed16 is codec 1 in adaptive_head_transfer.py. Each alternative uses the same row substream.
                if not stratified:
                    rng=np.random.default_rng(np.random.SeedSequence([20261207,639,domain,r['physical'],1,seed]))
                    draws=sample_ids(writer.cdf,maxi,rng).astype(writer.fmt.idtype)
                for k in METHODS:
                    if stratified:
                        # Each count has its own stratum boundaries, sharing the original fixed16 row words.
                        rng=np.random.default_rng(np.random.SeedSequence([20261207,640,domain,r['physical'],seed]))
                        draws=sample_ids(writer.cdf,counts[k][i],rng,stratified=True).astype(writer.fmt.idtype)
                    payload=head+draws[:counts[k][i]].tobytes()
                    files[k][seed].write(payload.ljust(BUDGET,b'\0') if k=='fixed' else payload)
        if i+1!=len(meta): raise ValueError('Incomplete teacher pass')
        for k in METHODS:
            for f in files[k]:
                pad=len(meta)*BUDGET-f.tell()
                if not 0<=pad<4:
                    raise ArithmeticError('File length mismatch')
                f.write(bytes(pad))


def replay(seedfiles,vocabs,obs,full_rows,scores,stratified=False):
    n=len(vocabs)
    perm=np.random.Generator(np.random.PCG64(4189)).permutation(n)
    started=perf_counter()
    recs={}
    access={};readout={k:0. for k in METHODS}
    for k,path in seedfiles.items():
        tick=perf_counter()
        reader=Reader(path,vocabs,k)
        try:
            recs[k]=[None]*n
            for i in perm:
                recs[k][i]=reader.read(int(i))
        finally:
            reader.close()
        access[k]=perf_counter()-tick
    read_seconds=perf_counter()-started
    check={k:np.zeros_like(scores[k][0]) for k in METHODS}
    direct={k:0. for k in METHODS}
    for i,(meta,z,q,_) in enumerate(full_rows()):
        if meta!=obs[i]: raise ValueError('Replay row identity mismatch')
        ell=-log_probs(q)
        for k in METHODS:
            tick=perf_counter()
            check[k]+=recs[k][i].expectation(ell)
            readout[k]+=perf_counter()-tick
        if len(q)==2:
            rec=recs['fixed'][i]
            residual=lattice(np.exp(log_probs(z)))
            residual[rec.ids]-=(GRID*rec.head).astype(np.int64)
            if np.any(residual<0) or residual.sum()/GRID!=rec.mass:
                raise ValueError('Invalid grid residual in stored reference')
            if rec.mass:
                law=residual/residual.sum()
                x=q[1].astype(float)-q[0].astype(float)
                centered=x-np.sum(law*x)
                single=rec.mass**2*np.sum(law*centered**2)
                for k in METHODS:
                    count=len(recs[k][i].samples)
                    if stratified:
                        from variable_rate_strata import direct_scalar
                        direct[k]+=direct_scalar(residual,count,rec.mass,x)
                    else:
                        direct[k]+=single/count
    delta=max(np.max(abs(check[k]/n-scores[k][0])) for k in METHODS)
    if delta>1e-11: raise ValueError(f'Seed-zero independent replay differs by {delta}')
    return dict(random_read_seconds=read_seconds,full_replay_seconds=perf_counter()-started,
                random_file_read_seconds=access,candidate_dot_seconds=readout,
                direct_scalar_pair_sd={k:float(np.sqrt(v)/n) for k,v in direct.items()} if len(q)==2 else None,
                max_abs_mean_difference=float(delta),rows=n,random_access_order_i64le_sha256=hashlib.sha256(perm.astype('<i8').tobytes()).hexdigest())


def standalone_replay(mode,cache,out,stratified=False):
    """A separate process needs the public inventory, candidate stream and seed-zero files."""
    _,_,candidate_count,_=CONFIG[mode]
    _,full=sources(mode,cache)
    with (out/'rows.csv').open(encoding='utf8',newline='') as f:
        rows=list(csv.DictReader(f))
    meta=[dict(doc=r['doc'] if mode.startswith('lfm') else int(r['doc']),
               position=int(r['position']),physical=int(r['physical'])) for r in rows]
    vs=[int(r['vocab']) for r in rows]
    with (out/'seeds.csv').open(encoding='utf8',newline='') as f:
        scores={r['method']:np.array([[float(r[f'candidate_{j}_ce']) for j in range(candidate_count)]])
                for r in csv.DictReader(f) if r['seed']=='0'}
    files={k:out/f'{k}-seed0.bin' for k in METHODS}
    reference=json.loads((out/'summary.json').read_bytes())
    for k,path in files.items():
        if digest_file(path)!=reference['methods'][k]['sha256']: raise ValueError(f'Payload digest mismatch: {k}')
    receipt=replay(files,vs,meta,full,scores,stratified)
    if receipt['direct_scalar_pair_sd'] is not None:
        err=max(abs(receipt['direct_scalar_pair_sd'][k]-reference['methods'][k]['conditional_pair_rms']) for k in METHODS)
        if err>1e-13:
            raise ArithmeticError(f'Separate integer-distribution variance check differs: {err}')
        receipt['max_abs_scalar_sd_difference']=err
    tv=reference['max_teacher_grid_tv_upper']
    logerr=reference['max_candidate_log_error_upper']
    numerics={'max_native_grid_tv_upper':tv,'max_log_normalization_error_upper':logerr,'methods':{}}
    u=2.**-53
    for k in METHODS:
        ops=HEAD+reference['methods'][k]['max_samples']+len(rows)+16
        gamma=ops*u/(1-ops*u)
        # enclose() already verified each candidate's native logit range <=512.
        readout=2*gamma*(513+np.log(max(vs)))
        numerics['methods'][k]={'max_pair_mean_grid_and_log_error_upper':float(np.nextafter(1024*tv+2*logerr,np.inf)),
                                'max_pair_positive_sum_roundoff_upper':float(np.nextafter(readout*(1+1e-12),np.inf))}
    (out/'replay.json').write_bytes((json.dumps(receipt,indent=2,sort_keys=True)+'\n').encode())
    (out/'numerical.json').write_bytes((json.dumps(numerics,indent=2,sort_keys=True)+'\n').encode())
    print(mode,receipt)


def run(mode,cache,out,stratified=False):
    _,n,c,domain=CONFIG[mode]
    out.mkdir(parents=True,exist_ok=True)
    teacher,full=sources(mode,cache)
    start=perf_counter()
    meta=[];vocabs=[];units=[]
    for r,z in teacher():
        meta.append(r);vocabs.append(len(z));units.append(make_writer(z).residual_units)
    if len(units)!=n or len({r['physical'] for r in meta})!=n:
        raise ValueError('Incorrect inventory')
    counts={};offsets={}
    for k in METHODS:
        counts[k],offsets[k]=allocate(vocabs,units,k)
    first_seconds=perf_counter()-start
    seedfiles={k:out/(k+'-seed0.bin') for k in METHODS}
    pairs=np.array(list(combinations(range(c),2)))
    a,b=pairs.T
    native=np.zeros(c)
    target_grid=np.zeros(c)
    var={k:np.zeros(len(pairs)) for k in METHODS}
    by_row={k:[] for k in METHODS} if stratified else None
    scores={k:np.zeros((SEEDS,c)) for k in METHODS}
    info=[]
    with TemporaryDirectory(prefix='variable-rate-',dir=cache) as workspace:
        tmp=Path(workspace)
        paths={k:[seedfiles[k]]+[tmp/f'{k}-{s}.bin' for s in range(1,SEEDS)] for k in METHODS}
        timed=perf_counter()
        encode(teacher,meta,vocabs,counts,offsets,paths,domain,stratified)
        encode_seconds=perf_counter()-timed
        start_score=perf_counter()
        with ExitStack() as stack:
            readers={k:[Reader(p,vocabs,k) for p in paths[k]] for k in METHODS}
            for readers_by_seed in readers.values():
                for reader in readers_by_seed: stack.callback(reader.close)
            for i,(r,z,q,_) in enumerate(full()):
                if r!=meta[i] or q.shape!=(c,vocabs[i]):
                    raise ValueError(f'Candidate/teacher rows are not aligned at row {i}')
                p=np.exp(log_probs(z))
                ell=-log_probs(q)
                writer=make_writer(z)
                grid=np.ldexp(writer.grid.astype(float),-52)
                tv=enclose(z,grid_p=grid)['tv']
                logerr=max(enclose(zi,observed_logp=-ei)['log_error'] for zi,ei in zip(q,ell))
                if tv>1e-8 or logerr>1e-8 or not np.isfinite(ell).all():
                    raise ValueError('Grid/log-softmax numerical profile exceeded')
                native+=ell@p
                target_grid+=ell@grid
                # Exact-law single-draw variance of the normalized candidate contrast, evaluated in binary64.
                rowvar=None if stratified else writer.pair_variances(q,pairs)*writer.draws
                for k in METHODS:
                    if stratified:
                        from variable_rate_strata import variances
                        vi=variances(writer,counts[k][i],q,pairs)
                        by_row[k].append(vi)
                    else:
                        vi=rowvar/counts[k][i]
                    var[k]+=vi
                    for seed,reader in enumerate(readers[k]):
                        record=reader.read(i)
                        if len(record.samples)!=counts[k][i] or record.mass!=writer.mass:
                            raise ValueError('Reader disagrees with count or teacher residual')
                        scores[k][seed]+=record.expectation(ell)
                info.append(dict(row=i,doc=r['doc'],position=r['position'],physical=r['physical'],vocab=vocabs[i],
                                 mass_units=units[i],mass=writer.mass,teacher_grid_tv_upper=tv,candidate_log_error_upper=logerr,
                                 **{k+'_samples':counts[k][i] for k in METHODS}))
                if (i+1)%64==0: print(mode,i+1,flush=True)
        if len(info)!=n: raise ValueError('Truncated assessment')
        score_seconds=perf_counter()-start_score
    native/=n
    target_grid/=n
    for k in METHODS:
        scores[k]/=n
        var[k]/=n*n
    truegap=native[a]-native[b]
    bias=(target_grid[a]-target_grid[b])-truegap
    answer=dict(panel=mode,status='held-out' if mode=='qwen-holdout' and not stratified else 'exploratory',lock=None if stratified else LOCK,
                sampling='independent integer strata' if stratified else 'IID integer residual',
                rows=n,candidates=c,pairs=len(a),budget=n*BUDGET,true_candidate_ce=native.tolist(),
                exact_grid_candidate_ce=target_grid.tolist(),true_winner=int(native.argmin()),
                max_measured_grid_pair_bias=float(max(abs(bias))),max_teacher_grid_tv_upper=max(r['teacher_grid_tv_upper'] for r in info),
                max_candidate_log_error_upper=max(r['candidate_log_error_upper'] for r in info),
                mass_summary={key:float(v) for key,v in zip(('min','q25','median','q75','max'),np.quantile(np.array(units)/GRID,[0,.25,.5,.75,1.]))},
                largest_ten_percent_mass_share=float(sum(sorted(units,reverse=True)[:(n+9)//10])/sum(units)) if sum(units) else 0.,
                first_teacher_pass_seconds=first_seconds,encode_all_96_seconds=encode_seconds,score_all_96_seconds=score_seconds,
                seed0_replay=replay(seedfiles,vocabs,meta,full,scores,stratified),methods={})
    pairrows=[];seedrows=[]
    for k in METHODS:
        m=scores[k]
        gap=m[:,a]-m[:,b]
        errors=gap-truegap
        nids=np.array(counts[k])
        total_draws=int(nids.sum())
        wins=m.argmin(axis=1)
        regret=native[wins]-native.min()
        rms=float(np.sqrt(var[k].mean()))
        answer['methods'][k]=dict(conditional_pair_rms=rms,empirical_32seed_gap_rmse=float(np.sqrt(np.mean(errors**2))),
                                  original_target_theoretical_rms=float(np.sqrt(np.mean(var[k]+bias**2))),
                                  min_samples=int(nids.min()),median_samples=float(np.median(nids)),max_samples=int(nids.max()),
                                  total_ids=total_draws,offset_bytes=0 if k=='fixed' else 4*(n+1),
                                  head_bytes=sum(head_size(v)[0] for v in vocabs),
                                  sample_bytes=sum(int(l)*head_size(v)[1] for l,v in zip(nids,vocabs)),
                                  padding_bytes=sum(BUDGET-head_size(v)[0]-int(l)*head_size(v)[1] for l,v in zip(nids,vocabs)) if k=='fixed' else n*BUDGET-offsets[k][-1],
                                  bytes=seedfiles[k].stat().st_size,sha256=digest_file(seedfiles[k]),seed0_winner=int(wins[0]),
                                  correct_seeds=int(np.sum(wins==native.argmin())),mean_regret=float(regret.mean()),
                                  worst_regret=float(regret.max()),winner_counts=np.bincount(wins,minlength=c).tolist())
        for j,(ca,cb) in enumerate(pairs):
            pairrows.append(dict(method=k,a=ca,b=cb,native_gap=truegap[j],grid_bias=bias[j],seed0_gap=gap[0,j],
                            conditional_variance=var[k][j],conditional_sd=np.sqrt(var[k][j]),
                            empirical_32seed_rmse=np.sqrt(np.mean(errors[:,j]**2))))
        for seed in range(SEEDS):
            seedrows.append(dict(method=k,seed=seed,winner=wins[seed],true_regret=regret[seed],
                            gap_rmse=np.sqrt(np.mean(errors[seed]**2)),pair_gap_if_one=gap[seed,0] if len(a)==1 else '',
                            **{f'candidate_{j}_ce':v for j,v in enumerate(m[seed])}))
    methods=answer['methods'];best=methods['variable']['conditional_pair_rms']
    answer['conditional_rms_reduction']={k:(1-best/methods[k]['conditional_pair_rms']
                                            if methods[k]['conditional_pair_rms'] else None) for k in ('fixed','equal')}
    if not stratified:
        answer['passes_prespecified_25pct_comparison']=all(x is not None and x>=.25 for x in answer['conditional_rms_reduction'].values())
    else:
        answer['parent_iid_protocol']=LOCK
        answer['status']='post-hoc stratified comparison after the IID holdout result'
        np.savez_compressed(out/'row-pair-variances.npz',pairs=pairs,**{k:np.stack(by_row[k]) for k in METHODS})
    write_csv(out/'rows.csv',info);write_csv(out/'pairs.csv',pairrows);write_csv(out/'seeds.csv',seedrows)
    (out/'summary.json').write_bytes((json.dumps(answer,indent=2,sort_keys=True,allow_nan=False)+'\n').encode())
    print(mode,answer['conditional_rms_reduction'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=CONFIG)
    p.add_argument('--cache',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--replay-only',action='store_true')
    p.add_argument('--stratified',action='store_true',help='Post-hoc equal-integer-strata comparison; writes a separate directory')
    args=p.parse_args()
    action=standalone_replay if args.replay_only else run
    stem='variable-rate-strata-' if args.stratified else 'variable-rate-'
    action(args.mode,args.cache or ROOT/'build'/CONFIG[args.mode][0],args.out or ROOT/'results'/(stem+args.mode),args.stratified)
