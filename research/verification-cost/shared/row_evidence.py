"""Archive per-row outward interval ticks for compact summation and raw-data verification."""
import csv
import gzip
import hashlib
import math
import sys
import numpy as np
from shared_permutation import OUT, load
from market_score import certified_softmax, opened_bounds

SCALE=1<<40
def run(name):
    z,a,b,cases=load(name)
    orders={'identity':np.arange(z.shape[1]),'fixed':np.load(OUT/(name+'-permutation.npy'))}
    if name=='smol':
        sparse=np.arange(z.shape[1])
        xy=np.fromfile(OUT/'smol-sparse-swaps.bin','<u2').reshape(-1,2)
        sparse[xy[:,0]]=xy[:,1]
        sparse[xy[:,1]]=xy[:,0]
        orders['sparse']=sparse
    with gzip.open(OUT/(name+'-rows.csv.gz'),'wt',newline='',encoding='utf8') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['row','case','scenario','lower_ticks','upper_ticks','fp32_valid_logits_sha256','same_ids_and_logits_above_cutoff'])
        for i,zz in enumerate(z):
            aa,bb=a[i].astype(float),b[i].astype(float)
            za,zb=certified_softmax(aa)[2],certified_softmax(bb)[2]
            cutoff=np.partition(zz,-512)[-512]
            for scenario,perm in orders.items():
                alt=zz[perm]
                assert np.array_equal(np.sort(perm),np.arange(len(perm)))
                assert np.array_equal(alt[zz>=cutoff],zz[zz>=cutoff]) and np.array_equal(alt>=cutoff,zz>=cutoff)
                lo,hi=opened_bounds(certified_softmax(alt),aa,bb,za,zb)
                writer.writerow([i,cases[i],scenario,math.floor(lo*SCALE),math.ceil(hi*SCALE),
                                 hashlib.sha256(np.ascontiguousarray(alt).view(np.uint8)).hexdigest(),1])
    print(name,'verified',len(z),len(orders),flush=True)

if __name__=='__main__':
    run(sys.argv[1])
