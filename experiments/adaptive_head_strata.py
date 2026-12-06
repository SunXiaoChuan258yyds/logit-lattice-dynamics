"""Equal-byte independent integer-strata experiment, including the same-mechanism FP32 tail control."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from adaptive_head import BUDGET, GRID, Format, decode, lattice, log_probs, prepare, sample_ids, simultaneous_radius, stratified_variances
from adaptive_head_numerics import enclose, U
from adaptive_head_transfer import ROOT, NSEED, table
from rank_consumer import encode_teacher
from transfer_packets import rows_lfm, rows_qwen


class ExactHeadTail:
    """Incumbent header, also used when generating the original packet."""
    def __init__(self,z,p,fmt):
        ids,_=encode_teacher(z,256)
        self.fmt=fmt
        self.ids=ids.astype(fmt.idtype)
        self.h=p[ids].astype('<f4')
        tail=p.copy();tail[ids]=0.
        self.t=np.float32(tail.sum())
        y=lattice(p);y[ids]=0
        self.cdf=np.cumsum(y,dtype=np.int64)
        self.n=(BUDGET-4-256*(fmt.w+4))//fmt.w
        gridtail=y/max(1,int(self.cdf[-1]))
        expectation=float(self.t)*gridtail
        expectation[ids]+=self.h.astype(float)
        # Absolute weights may not sum to one, so use L1 and |d| <= osc(d)
        # for any contrast between two *normalized* candidates.
        self.l1_to_grid=float(np.abs(expectation-lattice(p)/GRID).sum()+1e-12)
    def encode(self,rng):
        sample=sample_ids(self.cdf,self.n,rng,stratified=True)
        row=self.ids.tobytes()+self.h.tobytes()+self.t.tobytes()+sample.astype(self.fmt.idtype).tobytes()
        return row.ljust(BUDGET,b'\0')
    def expectation(self,payload,cq):
        w=self.fmt.w;k=256
        ids=np.frombuffer(payload,dtype=self.fmt.idtype,count=k)
        h=np.frombuffer(payload,dtype='<f4',count=k,offset=w*k).astype(float)
        mass=np.frombuffer(payload,dtype='<f4',count=1,offset=k*(w+4))[0]
        ids2=np.frombuffer(payload,dtype=self.fmt.idtype,count=self.n,offset=k*(w+4)+4)
        return cq[:,ids]@h+float(mass)*cq[:,ids2].mean(axis=1)


def run(mode,out):
    is_q=mode=='qwen'; n,c,domain=(640,2,2) if is_q else (192,16,1)
    src=rows_qwen(ROOT/'build/qwen-public-transfer') if is_q else rows_lfm(ROOT/'build'/('lfm-transfer-cpu' if mode=='lfm-cpu' else 'lfm-transfer'))
    pairs=np.array(list(combinations(range(c),2)));a,b=pairs.T
    names=['adaptive16','fixed16','relative16','head_tail']
    true=np.zeros(c);means={key:np.zeros((NSEED,c)) for key in names}
    vars_={key:[] for key in names}; raws={key:bytearray() for key in names}
    stats={key:[] for key in names};rows=[];spans=[]
    native_max=0.;candidate_max=0.;incumbent_max=0.
    for i,(meta,z,q,_) in enumerate(src):
        p=np.exp(log_probs(z));cq=log_probs(q);true-=cq@p
        fmt=Format(len(p));wr=prepare(p,fmt)
        tv=enclose(z,grid_p=wr.grid/GRID)['tv']
        ce=max(enclose(zi,observed_logp=ci)['log_error'] for zi,ci in zip(q,cq))
        if tv>1e-8 or ce>1e-8 or np.max(np.abs(cq))>600:
            raise ArithmeticError('Native numerical profile exceeded')
        native_max=max(native_max,tv);candidate_max=max(candidate_max,ce)
        slack=8*U*max(1.,float(np.abs(q).max()))
        spans.append([np.nextafter(np.ptp(q[cb].astype(float)-q[ca].astype(float))+slack,np.inf) for ca,cb in pairs])
        for j,key in enumerate(names):
            if key=='head_tail':
                ht=ExactHeadTail(z,p,fmt)
                if ht.l1_to_grid>1e-7:
                    raise ArithmeticError('FP32 head and tail mass allowance exceeded')
                incumbent_max=max(incumbent_max,ht.l1_to_grid)
                count=ht.n;t=float(ht.t);k=256
                v=stratified_variances(ht.cdf,count,t,q,pairs)
            else:
                if key=='fixed16':
                    active=prepare(p,Format(len(p),fixed_k=256))
                elif key=='relative16':
                    active=prepare(p,fmt,criterion='relative')
                else:
                    active=wr
                count=active.draws;t=active.mass;k=len(active.ids)
                v=active.pair_variances(q,pairs,stratified=True)
            vars_[key].append(v)
            for seed in range(NSEED):
                # All four designs share the per-row seed; no candidate affects the writer.
                rng=np.random.default_rng(np.random.SeedSequence([20261207,640,domain,meta['physical'],seed]))
                if key=='head_tail':
                    packet=ht.encode(rng);estimate=ht.expectation(packet,cq)
                else:
                    packet=active.encode(rng,stratified=True);estimate=decode(packet,active.fmt).expectation(cq)
                means[key][seed]-=estimate
                if seed==0: raws[key].extend(packet)
            stats[key].append([t,count])
            rows.append(dict(row=i,source_row=meta['physical'],method=key,k=k,N=count,T=t))
        if (i+1)%64==0: print(mode,'strata',i+1,flush=True)
    if len(spans)!=n: raise ValueError('Incomplete panel')
    out.mkdir(parents=True,exist_ok=True)
    true/=n;truth=true[a]-true[b];bounds=[];seeds=[]
    result=dict(mode=mode,status='post-hoc; native library and sampled positions held fixed',n=n,
        method='one independent uniform integer per stratum in vocabulary-ID order',
        max_native_teacher_tv=native_max,max_candidate_log_error=candidate_max,max_fp32_control_l1_to_grid=incumbent_max,methods={})
    for key in names:
        st=np.array(stats[key]);m=means[key]/n;gap=m[:,a]-m[:,b];errors=gap-truth
        regret=true[np.argmin(m,axis=1)]-true.min()
        # Within each stratum the full vocabulary range is available to the reader.
        tol=1e-8+(1e-7 if key=='head_tail' else 0)
        rad=simultaneous_radius(np.full(n,1/n),st[:,0],st[:,1],np.asarray(spans),len(a),tv_error=tol,score_error=3e-8)
        v=np.asarray(vars_[key]).sum(axis=0)/n**2
        data=bytes(raws[key]);(out/(key+'-seed0.bin')).write_bytes(data)
        result['methods'][key]=dict(conditional_pair_rms=float(np.sqrt(v.mean())),empirical_32seed_gap_rmse=float(np.sqrt(np.mean(errors**2))),
            correct_choice_rate=float(np.mean(m.argmin(axis=1)==true.argmin())),mean_regret=float(regret.mean()),worst_regret=float(regret.max()),
            seed0_covered=int((np.abs(errors[0])<=rad).sum()),seed0_decisive=int((np.abs(gap[0])>rad).sum()),witness_sha256=hashlib.sha256(data).hexdigest())
        for j,(ca,cb) in enumerate(pairs):
            bounds.append(dict(method=key,a=ca,b=cb,full_gap=truth[j],seed0_gap=gap[0,j],halfwidth=rad[j],conditional_variance=v[j]))
        for seed in range(NSEED):
            seeds.append(dict(method=key,seed=seed,choice=m[seed].argmin(),regret=regret[seed],gap_rmse=np.sqrt(np.mean(errors[seed]**2))))
    table(out/'rows.csv',rows);table(out/'pair-bounds.csv',bounds);table(out/'seed-results.csv',seeds)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    np.savez_compressed(out/'row-variances.npz',pairs=pairs,**{k:np.asarray(v) for k,v in vars_.items()})


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['qwen','lfm','lfm-cpu'])
    args=ap.parse_args()
    run(args.mode,ROOT/'results'/('adaptive-head-strata-'+args.mode))

