"""Post-protocol assignment dual with exact integer row prices and certified dot bounds."""
import argparse
import json
import math
import numpy as np
from shared_permutation import OUT, load
from market_score import certified_softmax


def run(count):
    z,a,b,_=load('qwen')
    n,v=z.shape
    mask=np.ones(v,dtype=bool)
    for row in z: mask &= row<np.partition(row,-512)[-512]
    ids=np.flatnonzero(mask)
    sx=1<<40
    sy=1<<18
    p=np.empty((len(ids),n),np.float32)
    d=np.empty_like(p)
    alpha=np.zeros(len(ids),np.int64)
    beta=np.zeros(len(ids),np.int64)
    totals=np.zeros(len(ids),np.int64)
    maxy=0
    price_bound=0
    independent_gain=0
    errors=0.
    for r,row in enumerate(z):
        t=certified_softmax(row)
        x=np.rint(sx*t[0][ids]).astype(np.int64)
        delta=b[r,ids].astype(float)-a[r,ids].astype(float)
        y=np.rint(sy*delta).astype(np.int64)
        totals+=x
        p[:,r]=x
        d[:,r]=y
        xmax=int(x.max());ymax=int(abs(y).max())
        maxy=max(maxy,ymax)
        price_bound+=2*xmax*ymax
        assert price_bound < 2**62 and int(x.sum())*ymax < 2**62
        xs=np.argsort(x,kind='stable'); ys=np.argsort(y,kind='stable')
        xx,yy=x[xs],y[ys]
        A=np.r_[np.int64(0),np.cumsum(np.diff(xx)*yy[:-1],dtype=np.int64)]
        alpha[xs]+=A
        beta[ys]+=xx*yy-A
        independent_gain+=int(xx@yy)-int(x@y)
        errx=len(ids)/(2*sx)+2*t[1]+np.finfo(float).eps
        errors+=2*errx*float(abs(delta).max()) + (int(x.sum())/sx)/sy
    # Positive mass scores choose the tested dual constraints only. The rest
    # retain their exact 1D prices. All fixed-point originals remain feasible.
    selected=np.argsort(-totals,kind='stable')[:count]
    unit=float(sx*sy)
    primal=json.loads((OUT/'qwen-relaxation.json').read_bytes())['original'][1]
    corr=0
    stages=[]
    for k in range(0,len(selected),32):
        ix=selected[k:k+32]
        dot=p[ix]@d.T
        gap=dot.astype(float)-beta[None,:]
        # FP32 conversion of both integer inputs and a conventional 168-term
        # dot with FP32 multiplication/addition: gamma_340 < 2.1e-5.
        # Use 1/32768; the product with integer sums is rounded upwards below.
        for j,i in enumerate(ix):
            # The extra 32 ticks cover int-to-FP64 beta conversion and subtraction
            # only when the accumulated price bound is within the asserted range.
            mag=(1+abs(int(alpha[i]))+price_bound+maxy*int(totals[i]))
            guard=(maxy*int(totals[i])+32767)//32768 + (8*mag+(1<<52)-1)//(1<<52) + 8
            upper=math.ceil(float(gap[j].max()))+guard
            corr+=max(0,int(alpha[i])-upper)
        if k+len(ix) in [32,128,512,2048,count]:
            value=math.nextafter(primal+(independent_gain-corr)/unit/n + errors/n + 1e-12,math.inf)
            stages.append(dict(donors=k+len(ix),dual_improvement_integer=corr,upper_nat=value))
        if stages and stages[-1]['upper_nat'] < 0.00009:
            break
    report=dict(panel='qwen',status='exploratory post-protocol certificate',rows=n,movable=len(ids),sx=sx,sy=sy,
                integer_independent_gain=independent_gain,quantization_allowance_per_row=errors/n,
                original_upper=primal,stages=stages,upper_nat=stages[-1]['upper_nat'])
    (OUT/'qwen-dual-upper.json').write_text(json.dumps(report,indent=2),'utf8')
    print(report,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--count',type=int,default=2048)
    run(ap.parse_args().count)
