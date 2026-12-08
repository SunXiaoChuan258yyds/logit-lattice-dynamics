"""Exact fixed-histogram bound at the public Qwen3.5-4B cache width."""
from fractions import Fraction as F
import ctypes as C
import hashlib
import json
import math
import sys
import numpy as np
from native_oracle import HERE,ROOT,SOURCE,ZIG,compiled_oracle,subset
sys.path.insert(0,str(ROOT/"research/prospective-audit/native/orbits"))
from check_cpp_writer import compiled_writer

V=248320
N=386*383
GAMMA=F(1,10000)


def count_sequences(counts):
    w=math.factorial(sum(counts))
    # Equal multiplicities can be grouped before the one large exact integer division.
    u,n=np.unique(counts,return_counts=True)
    denom=math.prod(math.factorial(int(c))**int(k) for c,k in zip(u,n))
    return w//denom


def integer_ticks(x):
    a=[float(v).as_integer_ratio() for v in x]
    e=max(q.bit_length()-1 for _,q in a)
    return e,[n<<(e-(q.bit_length()-1)) for n,q in a]


def numerical(m,oracle,write):
    counts=np.full(m,V//m,dtype=int);counts[:V%m]+=1
    idx=np.repeat(np.arange(m),counts)
    z=(idx.astype("<f4")/np.float32(m-1)).astype("<f4")
    native=write(z)
    _,lp,active=subset(native,V)
    assert len(active)==V and len(np.unique(native[4:]))==m
    starts=np.r_[0,np.cumsum(counts)[:-1]]
    ll=lp[starts]
    assert np.all(np.diff(ll)>0)
    crt=oracle.crt;crt.expf.argtypes=[C.c_float];crt.expf.restype=C.c_float
    crt.log.argtypes=[C.c_double];crt.log.restype=C.c_double
    pw=np.array([crt.expf(float(v)) for v in ll],"<f4")
    input_terms=np.array([crt.expf(float(float(v)-1.)) for v in z[starts]],"<f4")
    assert min(input_terms)>=.25 and max(input_terms)==1 and (V*(1<<25)).bit_length()<=53
    norm=np.float32(crt.log(float(V-1)))
    distance=2.**45
    assert crt.expf(-distance)==0.
    base=np.asarray(pw*np.asarray(ll+norm,dtype="<f4"),dtype="<f4")
    special=np.asarray(pw*np.asarray(np.asarray(ll+np.float32(distance),dtype="<f4")+norm,dtype="<f4"),dtype="<f4")
    assert np.array_equal(special.astype(float),pw.astype(float)*distance)
    e1,t1=integer_ticks(base);e2,t2=integer_ticks(special);e=max(e1,e2)
    shifts=[(b<<(e-e2))-(a<<(e-e1)) for a,b in zip(t1,t2)]
    minstep=F(min(b-a for a,b in zip(shifts,shifts[1:])),1<<e)
    coeff=F(V,2**53-V)
    err=coeff*(V*F(float(np.max(np.abs(base))))+F(float(np.max(np.abs(special)))))
    onegap=minstep-2*err
    # In the separating query both future candidates are identical all-zero
    # rows outside the selected position. Only one row contains a large term.
    regular=np.asarray(pw*np.asarray(ll+np.float32(crt.log(float(V))),dtype="<f4"),dtype="<f4")
    otherrow=V*F(float(np.max(np.abs(regular))))*(1+coeff)
    maxrow=V*F(float(np.max(np.abs(base))))+F(float(np.max(np.abs(special))))+err
    abs_mean=(maxrow+(N-1)*otherrow)/N
    average_guard=2*(F(N+2,2**53-N-2)+F(2,2**53))*abs_mean
    panelgap=onegap/N-average_guard
    assert panelgap>2*GAMMA
    # One real writer permutation and two full-vocabulary opposing candidate queries.
    swap=z.copy();j=int(starts[m//2]);k=int(starts[m//2+1])
    swap[j],swap[k]=z[k],z[j]
    other=write(swap)
    assert np.array_equal(other[:4],native[:4]) and other[4+j]==native[4+k] and other[4+k]==native[4+j]
    az=np.zeros(V,"<f4");bz=az.copy();az[j]=-distance;bz[k]=-distance
    aa=oracle.score(az,native,0)["kld"];ab=oracle.score(bz,native,0)["kld"]
    ba=oracle.score(az,other,0)["kld"];bb=oracle.score(bz,other,0)["kld"]
    assert min(ab-aa,ba-bb)>=float(onegap)
    total=count_sequences(counts);ceil=(total-1).bit_length()
    return dict(vocab=V,levels=m,chunks=386,rows_per_chunk=383,archive_rows=N,
        low_count=int(counts.min()),high_count=int(counts.max()),n_high=int((counts==counts.max()).sum()),
        row_minimum_fixed_bits=ceil,lower_bits_per_token=(ceil-1)/V,
        archive_safe_floor_bits=N*(ceil-1),budget_8bit_plus_header=8*V+64,
        native_bits=16*V+64,teacher_row_sha256=hashlib.sha256(native.tobytes()).hexdigest(),
        scale=float(native[:4].view("<f4")[0]),min_logp=float(ll.min()),max_logp=float(ll.max()),
        min_active_exp=float(pw.min()),max_active_exp=float(pw.max()),D=distance,
        min_far_replacement_spacing=float(minstep),binary64_row_error_upper=float(np.nextafter(float(err),np.inf)),
        min_gap_per_changed_row_lower=float(np.nextafter(float(onegap),-np.inf)),
        full_archive_mean_gap_lower=float(np.nextafter(float(panelgap),-np.inf)),
        actual_adjacent_swap=dict(source=[aa,ab],reversed=[ba,bb]))


def run():
    with compiled_oracle() as o,compiled_writer(SOURCE,ZIG) as (write,_):
        result=numerical(65536,o,write)
    print(result)
    if "--save" in sys.argv:(HERE/"machine-bound.json").write_bytes((json.dumps(result,indent=2,sort_keys=True)+"\n").encode())
if __name__=="__main__":run()
