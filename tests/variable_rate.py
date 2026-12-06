"""Boundary, exact-budget and random-address checks for the cross-position residual codec."""
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from adaptive_head import BUDGET, GRID, Format, prepare, sample_ids, stratified_variances
from variable_rate_format import METHODS, Reader, allocate, head_bytes, head_size, unpack_row
from variable_rate_strata import direct_scalar, wide_variances


def invalid(fn):
    try: fn()
    except (ValueError,IndexError): return
    raise AssertionError('Expected format rejection')


def check():
    invalid(lambda:head_size(0)); invalid(lambda:head_size(2**32+1))
    assert head_size(65536)==(1024,2) and head_size(65537)==(1536,4)
    assert allocate([65536]*4,[4,2,1,0],'variable',budget=1037)[0]==[8,4,3,1]
    assert allocate([65536]*4,[0]*4,'variable',budget=1037)==allocate([65536]*4,[1]*4,'equal',budget=1037)
    invalid(lambda:allocate([6],[0],'variable',budget=9))
    vs=[65536,65537,1]
    ps=[]
    for v in vs:
        p=np.zeros(v);p[v-1]=1 if v==1 else .99998
        if v>1: p[0]=1-p[-1]
        ps.append(prepare(p,Format(v,fixed_k=min(v,256))))
    assert ps[-1].residual_units==0
    with TemporaryDirectory() as temp:
        file=Path(temp)/'packet.bin'
        for method in METHODS:
            counts,offsets=allocate(vs,[p.residual_units for p in ps],method)
            assert min(counts)>=1
            raw=bytearray() if offsets is None else bytearray(np.array(offsets,dtype='<u4').tobytes())
            rng=np.random.default_rng(47)
            for j,(p,n) in enumerate(zip(ps,counts)):
                samples=sample_ids(p.cdf,n,rng).astype(p.fmt.idtype)
                blob=head_bytes(p)+samples.tobytes()
                raw.extend(blob.ljust(BUDGET,b'\0') if method=='fixed' else blob)
            file.write_bytes(raw.ljust(BUDGET*len(vs),b'\0'))
            with file.open('rb') as f: stored=f.read()
            reader=Reader(file,vs,method)
            try:
                for j in (2,0,1):
                    rec=reader.read(j)
                    assert len(rec.samples)==counts[j] and rec.mass==ps[j].residual_units/GRID
                    assert max(rec.ids)==vs[j]-1
                assert reader.read(2).expectation(np.array([5.]))==5.
                invalid(lambda:reader.read(-1));invalid(lambda:reader.read(len(vs)))
            finally: reader.close()
            if offsets is not None:
                corrupt=bytearray(stored)
                struct.pack_into('<I',corrupt,4,offsets[0])
                file.write_bytes(corrupt)
                invalid(lambda:Reader(file,vs,method))
                file.write_bytes(stored[:-1])
                invalid(lambda:Reader(file,vs,method))
    invalid(lambda:unpack_row(b'\x00'*1025,65536))
    z=np.array([[.1,.25,.75,1.],[.3,.1,.05,.2],[0.,3.,.2,.1]])
    pairs=np.array([[0,1],[0,2],[1,2]])
    for counts,draws in [([0,3,0,2],1),([1,1,1,1],4),([1,3,0,5],11),
                         ([GRID//2,0,GRID//3,GRID//7],13033),([0,0,0,0],8)]:
        y=np.array(counts,dtype=np.int64);cdf=np.cumsum(y)
        total=int(cdf[-1]);mass=total/GRID if total>20 else float(total>0)
        actual=wide_variances(cdf,draws,mass,z,pairs)
        scalar=np.array([direct_scalar(y,draws,mass,z[b]-z[a]) for a,b in pairs])
        assert np.allclose(actual,scalar,rtol=3e-12,atol=1e-22),(actual,scalar)
        if total*draws<2**63:
            assert np.allclose(actual,stratified_variances(cdf,draws,mass,z,pairs),rtol=3e-12,atol=1e-22)
    print('variable-rate format checks passed')


if __name__=='__main__': check()
