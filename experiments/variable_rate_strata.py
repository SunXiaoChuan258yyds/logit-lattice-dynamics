"""Integer intersections for one independent residual-CDF draw per equal stratum, including >64-bit endpoints."""
import numpy as np

from adaptive_head import stratified_variances


def scaled_words(a,b):
    # a <= 2**52 and b < 2**32. Two base-2**31 words represent the product without overflow.
    base=1<<31
    low=(a%base)*b
    return (a//base)*b+low//base,low%base


def wide_variances(cdf,count,mass,z,pairs):
    total=int(cdf[-1])
    if total==0: return np.zeros(len(pairs))
    if not 1<=count<2**32: raise ValueError('Invalid stratum count')
    ids=np.flatnonzero(np.diff(cdf,prepend=np.int64(0)))
    h1,l1=scaled_words(cdf[ids],count)
    h2,l2=scaled_words(np.int64(total),np.arange(count+1,dtype=np.int64))
    hi=np.concatenate([h1,h2]);lo=np.concatenate([l1,l2])
    order=np.lexsort((lo,hi))
    hi,lo=hi[order],lo[order]
    # At a shared boundary both the token endpoint and stratum start count before the next segment.
    last=np.r_[np.flatnonzero((hi[:-1]!=hi[1:])|(lo[:-1]!=lo[1:])),len(hi)-1]
    token_count=np.cumsum(order<len(ids))[last][:-1]
    stratum=(np.cumsum(order>=len(ids))[last]-1)[:-1]
    lengths=np.diff(hi[last])*(1<<31)+np.diff(lo[last])
    weights=lengths.astype(float)/total
    x=np.asarray(z,dtype=np.float64)[:,ids[token_count]]
    x-=x[:1].copy()
    start=np.r_[0,np.flatnonzero(np.diff(stratum))+1]
    means=np.add.reduceat(x*weights,start,axis=1)
    x-=means[:,stratum]
    cov=(x*weights)@x.T
    a,b=np.asarray(pairs,dtype=int).T
    return (mass/count)**2*np.maximum(0,cov[a,a]+cov[b,b]-2*cov[a,b])


def variances(w,count,q,pairs):
    if int(w.cdf[-1])*count<2**63:
        return stratified_variances(w.cdf,count,w.mass,q,pairs)
    return wide_variances(w.cdf,count,w.mass,q,pairs)


def direct_scalar(residual,count,mass,x):
    """Separate scalar formula using Python-integer endpoints and lower/upper support search."""
    total=int(residual.sum())
    if not total: return 0.
    ids=np.flatnonzero(residual)
    units=residual[ids]
    cdf=np.cumsum(units,dtype=np.int64)
    x=x[ids]
    accum=0.
    for j in range(count):
        left,right=j*total,(j+1)*total
        lo=int(cdf.searchsorted(left//count,side='right'))
        hi=int(cdf.searchsorted((right-1)//count,side='right'))
        if lo==hi: continue
        lens=np.empty(hi-lo+1,dtype=np.int64)
        lens[0]=int(cdf[lo])*count-left
        lens[-1]=right-int(cdf[hi-1])*count
        lens[1:-1]=units[lo+1:hi]*count
        if lens.sum()!=total: raise ArithmeticError('Stratum mass mismatch')
        w=lens/total
        vals=x[lo:hi+1]
        accum+=np.sum(w*(vals-np.sum(w*vals))**2)
    return (mass/count)**2*accum
