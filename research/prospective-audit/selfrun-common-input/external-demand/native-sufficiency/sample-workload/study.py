"""Compute exact registered menu contrasts and ideal conditional variances for all seeded caches."""
from fractions import Fraction as F
import math
from pathlib import Path

from sampler import BUDGETS, CROSS, HERE, MASS_UNIT, REPEATS, allocation, kernel, levels, load, np, row_samples, save, source
from evaluate import candidates, exact, ticks


def sum_samples(d,indices):
    if int(np.max(np.abs(d),initial=0))*indices.shape[1] >= 2**62:
        return d.astype(object)[indices].sum(axis=1)
    return d[indices].sum(axis=1)


def run():
    pairs = [tuple(p) for p in load(CROSS/"objects.json")["pairs"]]
    controls=load(HERE.parent/"random-workload/results.json")
    archives=load(HERE/"archives.json")
    names=[n for p in pairs for n in p]
    actual=candidates(names)
    accum = {(cap,p):[F(0)]*REPEATS for p in pairs for cap in BUDGETS}
    block = {}
    variance=dict.fromkeys(pairs,F(0))
    linear=dict.fromkeys(pairs,F(0))
    native=dict.fromkeys(pairs,F(0))
    native_block={}
    kmax=allocation(BUDGETS[0])
    ks={cap:allocation(cap) for cap in BUDGETS}
    with kernel() as (weights,norm,env):
        assert env==archives["runtime"]==controls["runtime"]
        for c,j,target,raw,active in source():
            ids,weights_int,mass,_,_=levels(weights(raw,248320))
            assert len(ids)==active
            ranks=row_samples(c,j,weights_int,mass,kmax)
            data={}
            for n in names:
                arrays,ref,_=actual[n]
                arr,offset=arrays[c]
                z=arr[offset[j]]
                C=norm(z)
                assert ref[c,j]["target"]==target and float(np.float32(C-z[target]))==ref[c,j]["nll"]
                data[n]=(z[ids],C,F(ref[c,j]["kld"]))
            for p in pairs:
                a,b=p
                za,ca,ka=data[a]; zb,cb,kb=data[b]
                native[p]+=ka-kb
                native_block[c,p]=native_block.get((c,p),F(0))+ka-kb
                zall=np.r_[za,zb,np.float32(ca),np.float32(cb)]
                nz=zall[zall!=0]
                shift=max(0,min(149,24-int(np.frexp(nz)[1].min()))) if len(nz) else 0
                d=ticks(zb,shift)-ticks(za,shift)
                dc=int(ticks([ca],shift)[0])-int(ticks([cb],shift)[0])
                unit=MASS_UNIT<<shift
                dot=sum(int(w)*int(v) for w,v in zip(weights_int,d))
                dot2=sum(int(w)*int(v)**2 for w,v in zip(weights_int,d))
                linear[p]+=F(mass*dc+dot,unit)
                variance[p]+=F(mass*dot2-dot**2,unit**2)
                for cap,k in ks.items():
                    block.setdefault((cap,p,c),[F(0)]*REPEATS)
                    sums=sum_samples(d,ranks[:,:k]) if mass else [0]*REPEATS
                    for rep,sd in enumerate(sums):
                        value=F(mass*(k*dc+int(sd)),unit*k)
                        accum[cap,p][rep]+=value
                        block[cap,p,c][rep]+=value
    messages=[]
    for cap,k in ks.items():
        for idx,p in enumerate(pairs):
            truth=native[p]/64
            expect=linear[p]/64
            control=controls["pairs"][idx]
            assert list(p)==control["pair"]
            assert exact(truth)==control["machine"] and exact(expect)==control["linear_expectation"]
            var=variance[p]/(64**2*k)
            draws=[a/64 for a in accum[cap,p]]
            chunks={str(c):dict(truth=exact(nt/4),estimated_contrasts=[float(x/4) for x in block[cap,p,c]]) for (c,pp),nt in native_block.items() if pp==p}
            differences=[x-truth for x in draws]
            ties=sum(x==0 for x in draws)
            flips=sum(x*truth<0 for x in draws)
            wrong=sum((x>0)!=(truth>0) for x in draws)
            messages.append(dict(cap=cap,k=k,pair=list(p),truth=exact(truth),expectation=exact(expect),bias=exact(expect-truth),variance=exact(var),
                sd=math.sqrt(var),mean_signed_error=float(sum(differences)/REPEATS),
                mean_absolute_error=float(sum(map(abs,differences))/REPEATS),strict_flips=flips,ties=ties,
                regret_over_gamma=wrong if abs(truth)>F(1,10000) else 0,first=exact(draws[0]),
                empirical_central_limits=[float(sorted(draws)[i]) for i in (3,124)],
                estimated_contrasts=list(map(float,draws)),chunk_means=chunks,
                count_control={q:control[q] for q in ("std","mean_absolute_error","strict_flips","ties","regret_over_gamma","physical_first","physical_nearest")}))
    out=dict(registration="8d58fd89ee4deb2c7be9a3fb4e75c583cfd7fde4",draws=REPEATS,rows=64,chunk_blocks=16,
             model_weights={n:actual[n][2] for n in names},archives=archives["archives"],results=messages)
    save(HERE/"results.json",out)
    for m in messages:
        print(m["cap"],"/".join(m["pair"]),m["mean_absolute_error"],m["strict_flips"],m["sd"])


if __name__=="__main__":
    run()
