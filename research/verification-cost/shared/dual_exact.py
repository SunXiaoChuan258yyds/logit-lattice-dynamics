"""Exact integer assignment-dual verification on 8192 selected Qwen source IDs."""
import csv
from fractions import Fraction
import gzip
import json
from pathlib import Path
import math
import numpy as np
from shared_permutation import OUT,load
from market_score import certified_softmax

def run():
    z,a,b,_=load('qwen')
    n,v=z.shape; sx=1<<40; sy=1<<18
    ok=np.ones(v,bool)
    for row in z: ok &= row < np.partition(row,-512)[-512]
    ids=np.flatnonzero(ok); m=len(ids)
    # Binary64 exactly represents every integer stored here.
    X=np.empty((m,n),np.int64);Y=np.empty((m,n),np.float64,order='C')
    A=np.zeros(m,np.int64);B=np.zeros(m,np.int64)
    gain=0;max_y=0;abound=0
    errors=[]
    for r,row in enumerate(z):
        p,rel,_=certified_softmax(row)
        aa=a[r,ids].astype(float);bb=b[r,ids].astype(float);d=bb-aa
        # Knuth TwoSum establishes exact representation of each logit difference.
        bp=d-bb
        assert np.all(((bb-(d-bp))+(-aa-bp))==0)
        x=np.rint(p[ids]*sx).astype(np.int64)
        y=np.rint(d*sy).astype(np.int64)
        X[:,r]=x;Y[:,r]=y
        u=np.argsort(x,kind='stable');w=np.argsort(y,kind='stable')
        xx=x[u];yy=y[w]
        my=int(abs(y).max());mx=int(x.max());max_y=max(my,max_y)
        abound+=2*my*mx
        assert int(x.sum())*my<2**62 and abound<2**62
        price=np.zeros(m,np.int64)
        price[1:]=np.cumsum((xx[1:]-xx[:-1])*yy[:-1])
        A[u]+=price
        B[w]+=xx*yy-price
        gain+=int(xx@yy)-int(x@y)
        # For the mass difference use 2rel for the complete row; rounding
        # on the movable set adds m/(2*sx). Forward and permuted objectives
        # have the same error budget.
        drad=Fraction.from_float(float(abs(d).max()))
        errx=Fraction(m,2*sx)+2*Fraction.from_float(float(rel))+Fraction(1,1<<52)
        errors.append(2*errx*drad+Fraction(int(x.sum()),sx*sy))
    totalmass=X.sum(axis=1)
    chosen=np.argsort(-totalmass,kind='stable')[:8192]
    ticks=0; limits=[]
    detail=[]
    for t in range(0,len(chosen),32):
        idx=chosen[t:t+32]; xi=X[idx]
        high=(xi>>16).astype(float)
        low=(xi&65535).astype(float)
        assert int(high.sum(axis=1).max())*max_y<2**53 and int(low.sum(axis=1).max())*max_y<2**53
        assert int(totalmass[idx].max())*max_y+abound<2**62
        best=np.full(len(idx),-2**63,dtype=np.int64)
        # Every intermediate in each positive or signed dot is an integer of
        # absolute value <2^53, including products and every partial sum.
        for j in range(0,m,16384):
            sl=slice(j,j+16384); yblock=Y[sl].T
            val=((high@yblock).astype(np.int64)<<16)+(low@yblock).astype(np.int64)
            best=np.maximum(best,(val-B[sl]).max(axis=1))
        for i,hi in zip(idx,best):
            improvement=max(0,int(A[i])-int(hi))
            ticks+=improvement
            detail.append((int(ids[i]),int(A[i]),int(hi),improvement))
        if len(detail) in [32,128,512,2048,4096,8192]:
            limits.append((len(detail),ticks))
    table=OUT/'qwen-dual-donors.csv.gz'
    with gzip.open(table,'wt',newline='',encoding='utf8') as out:
        w=csv.writer(out,lineterminator='\n');w.writerow(['source_id','old_price','all_destination_max','decrease']);w.writerows(detail)
    base=Fraction.from_float(json.loads((OUT/'qwen-relaxation.json').read_bytes())['original'][1])
    err=sum(errors,Fraction(0))/n
    final=base+Fraction(gain-ticks,n*sx*sy)+err
    assert final<Fraction(-1,10000)
    result=dict(rows=n,sx=sx,sy=sy,eligible=m,checked_donors=len(detail),integer_gain=gain,integer_discount=ticks,
                source='exact integer replacement of joint upper prices',
                quantization_error_fraction=[err.numerator,err.denominator],original_upper_fraction=[base.numerator,base.denominator],
                upper_fraction=[final.numerator,final.denominator],upper_nat=math.nextafter(float(final),math.inf),
                stages=[dict(donors=k,discount=c,upper_nat=math.nextafter(float(base+Fraction(gain-c,n*sx*sy)+err),math.inf)) for k,c in limits])
    (OUT/'qwen-dual-exact.json').write_text(json.dumps(result,indent=2),'utf8')
    print(result['upper_nat'],flush=True)

if __name__=='__main__':
    run()
