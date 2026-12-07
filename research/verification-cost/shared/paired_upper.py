"""Post-protocol upper bound for a single shared map, using pairs of rows."""
import json
import math
import sys
from pathlib import Path
import numpy as np

from shared_permutation import OUT,load
from market_score import certified_softmax, opened_bounds
from verified_storage import pair_sum

def product_max(p,d):
    return pair_sum(np.sort(p)*np.sort(d))

def run(name):
    z,a,b,_=load(name)
    mask=np.ones(z.shape[1],dtype=bool)
    for zz in z: mask &= zz<np.partition(zz,-512)[-512]
    ids=np.flatnonzero(mask)
    total_ticks=0
    scale=1<<40
    steps=[]
    for i in range(0,len(z),2):
        ps=[]; ds=[]; upper=0.; error=0.
        for j in [i,i+1]:
            t=certified_softmax(z[j])
            aa=a[j].astype(float); bb=b[j].astype(float)
            dd=bb-aa
            za,zb=certified_softmax(aa)[2],certified_softmax(bb)[2]
            upper+=opened_bounds(t,aa,bb,za,zb)[1]
            ps.append(t[0][ids]); ds.append(dd[ids])
            error+=2*t[1]*float(np.ptp(dd[ids]))
        p,q=ps; d,e=ds
        direct=product_max(p,d)+product_max(q,e)
        rotated=.5*(product_max(p+q,d+e)+product_max(p-q,d-e))
        actual=pair_sum(p*d)+pair_sum(q*e)
        # |p|_1+|q|_1 < 2.01. Each pairwise sum has depth <= 18, and
        # |d +/- e| <= 2M. Includes two operand roundings, products, pair
        # sums, combining maxima, and final subtraction / base addition.
        M=max(float(abs(d).max()),float(abs(e).max()))
        guard=1024*np.finfo(float).eps*(1+M+abs(upper))
        step=math.ceil((upper+min(direct,rotated)-actual+error+guard)*scale)
        total_ticks+=step
        steps.append(dict(pair=[i,i+1],direct=direct,rotated=rotated,realized=actual,
                          base_upper=upper,softmax_allowance=error,rounding_allowance=guard,upper_ticks=step))
    result=dict(panel=name,grouping='successive native row pairs',source='post-protocol strengthening',
                rows=len(z),vocabulary=z.shape[1],scale=scale,steps=steps,
                upper_ticks=total_ticks,denominator=len(z)*scale,
                upper_nat=math.nextafter(total_ticks/(len(z)*scale),math.inf))
    (OUT/(name+'-paired-upper.json')).write_text(json.dumps(result,indent=2),'utf8')
    print(name,result['upper_nat'],flush=True)
if __name__=='__main__':
    run(sys.argv[1])
