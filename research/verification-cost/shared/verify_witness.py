"""Independent interval evaluation of a saved witness with a second packet rewriter."""
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
from shared_permutation import load,OUT,ROOT,cycle_stats
from market_score import certified_softmax,opened_bounds,certificate_packet,RECORD

def run(name):
    z,a,b,cases=load(name)
    f=OUT/(name+'-permutation.npy')
    perm=np.load(f); n,v=z.shape
    assert np.array_equal(np.sort(perm),np.arange(v))
    moved=np.flatnonzero(perm!=np.arange(v))
    stream=hashlib.sha256()
    if name=='qwen':
        original=np.fromfile(ROOT/'results/market/head512.bin',dtype=RECORD).reshape(n,512)
    bounds=[]
    for i,row in enumerate(z):
        alt=row[perm]
        ids=np.argsort(-row,kind='stable')[:512]
        assert np.all(row[moved]<row[ids[-1]])
        # Sorting is an exact float-bit multiset check on these finite arrays.
        assert np.array_equal(np.sort(alt.view(np.uint32)),np.sort(row.view(np.uint32)))
        assert np.array_equal(np.argsort(-alt,kind='stable')[:512],ids)
        aa,bb=a[i].astype(float),b[i].astype(float)
        za,zb=certified_softmax(aa)[2],certified_softmax(bb)[2]
        bounds.append(opened_bounds(certified_softmax(alt),aa,bb,za,zb))
        if name=='qwen':
            assert np.array_equal(ids,original[i]['id'])
            # Derive each numerator from the equal original FP32 logit, and the
            # denominator from the verified equal multiset. Copy only certified
            # scalar ticks; reserialize independently from the recomputed ID order.
            packet=np.empty(512,dtype=RECORD)
            packet['id']=ids;packet['ticks']=original[i]['ticks']
            stream.update(packet.tobytes())
    scale=1<<40
    lo=sum(math.floor(x[0]*scale) for x in bounds)
    hi=sum(math.ceil(x[1]*scale) for x in bounds)
    r=dict(panel=name,threshold='1/10000',ticks=[lo,hi],denominator=n*scale,
           nat=[math.nextafter(lo/(n*scale),-math.inf),math.nextafter(hi/(n*scale),math.inf)],
           perm_file_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),**cycle_stats(perm))
    if name=='qwen':
        r['rederived_packet_sha256']=stream.hexdigest()
        assert stream.digest()==hashlib.sha256(original.tobytes()).digest()
    (OUT/(name+'-independent.json')).write_text(json.dumps(r,indent=2),'utf8')
    print(r)

if __name__=='__main__':
    run(sys.argv[1])
