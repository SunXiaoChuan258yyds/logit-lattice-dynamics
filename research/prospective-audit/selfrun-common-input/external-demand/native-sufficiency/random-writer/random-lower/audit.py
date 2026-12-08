"""Explicit one-way lower bounds using rational intervals; optional pinned native replay."""
import argparse
from fractions import Fraction as F
import itertools
import json
from math import comb, isqrt
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
V, N = 248320, 147838
H, D = V//2, N*(V//2)
TAU = F(1210727, 2**31)
LAMBDA = H*TAU
GAMMA = F(1,10000)


def ceil(x):
    return -(x.numerator//-x.denominator)


def down(x, scale=10**16):
    return F((x.numerator*scale)//x.denominator,scale)


def root_lower(x, scale=10**32):
    return F(isqrt((x.numerator*scale**2)//x.denominator),scale)


def atan_interval(x):
    partial = sum((-1)**j*x**(2*j+1)/(2*j+1) for j in range(18))
    return partial,partial+x**37/37


def pi_ln2():
    l,u = atan_interval(F(1,5))
    a,b = atan_interval(F(1,239))
    pi_lo,pi_hi = 16*l-4*b,16*u-4*a
    x = F(1,3)
    k = 26
    ln2_hi = 2*(sum(x**(2*j+1)/(2*j+1) for j in range(k)) +
                   x**(2*k+1)/((2*k+1)*(1-x*x)))
    return pi_lo,pi_hi,ln2_hi


def entropy_bits(energy, ln2_hi):
    # Truncate a positive series from below. A downward rational cut limits expression sizes.
    z = down(energy/D)
    return D*sum(z**k/(2*k*(2*k-1)) for k in range(1,17))/ln2_hi


def bound(delta):
    pi_lo,pi_hi,ln2_hi = pi_ln2()
    eabs = D*root_lower(2/(pi_hi*(D+1)))
    req = max(F(0),eabs - 2*D*(GAMMA+delta)/LAMBDA)
    simple = req**2/(2*ln2_hi)
    entropy = entropy_bits(req**2,ln2_hi)
    # Smooth absolute value by an independent normal of standard deviation 768.
    s = 768
    correction = F(D,6*s**3)
    energy = max(F(0),pi_lo*max(F(0),req-correction)**2/2-s*s)
    smooth = entropy_bits(energy,ln2_hi)
    def fmt(b):
        return dict(bits_at_least=ceil(b),bytes_at_least=ceil(F(ceil(b),8)),
                    bits_per_coordinate_lower=float(down(b/(2*D),10**12)))
    return dict(delta=float(delta),eabs_lower=float(down(eabs)),required_correlation_lower=float(down(req)),
                pinsker=fmt(simple),binary_entropy=fmt(entropy),smoothed_entropy=fmt(smooth),
                smoothing_sd=s,entropy_positive_terms=16)


def small_check():
    for d in (2,4,6,8):
        signs = list(itertools.product((-1,1),repeat=d))
        actual = F(sum(abs(sum(x)) for x in signs),2**d)
        assert actual == F(d*comb(d,d//2),2**d)
    # Private writer samples one of two coordinates uniformly. Its one-bit message
    # gives posterior means (+/-1/2,+/-1/2); enumerate the optimal posterior action.
    signs = list(itertools.product((-1,1),repeat=2))
    excess = F(0)
    reward = F(0)
    for x,y,k in itertools.product(signs,signs,(0,1)):
        dot = sum(a*b for a,b in zip(x,y))
        action = 1 if x[k]*(y[0]+y[1]) >= 0 else -1
        excess += F(abs(dot)-action*dot,2*32)
        reward += F(action*dot,32)
    assert reward==F(1,2) and excess==F(1,4)
    return dict(exhaustive_dimensions=[2,4,6,8],private_one_bit_dimension=2,
                expected_reward=str(reward),expected_excess_unscaled=str(excess))


def physical():
    import os
    import sys
    for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[name] = "1"
    sys.path.insert(0,str(HERE.parents[1]))
    import ctypes as C
    import numpy as np
    from native_oracle import ROOT,SOURCE,ZIG,compiled_oracle,subset
    sys.path.insert(0,str(ROOT/"research/prospective-audit/native/orbits"))
    from check_cpp_writer import compiled_writer
    f = lambda x: struct.unpack("<f",struct.pack("<f",x))[0]
    rng = np.random.default_rng(4615203)
    x = rng.integers(0,2,H)
    coords = 2*np.arange(H)
    teacher = np.full(V,-128,dtype="<f4")
    teacher[coords+x]=0.
    fixtures = []
    with compiled_writer(SOURCE,ZIG) as (writer,wm),compiled_oracle() as scorer:
        e,lg = scorer.crt.expf,scorer.crt.log
        e.argtypes,e.restype = [C.c_float],C.c_float
        lg.argtypes,lg.restype = [C.c_double],C.c_double
        assert e(-128)==0 and e(0)==1 and 0<F(e(-70))*H<F(1,2**53)
        c=f(lg(H))
        raw = writer(teacher)
        _,lp,active = subset(raw,V)
        assert np.array_equal(active,coords+x)
        assert np.all(raw[4:][active]==65535) and np.all(raw[4:][coords+1-x]==0)
        high,low = float(lp[active[0]]),float(lp[coords[0]+1-x[0]])
        p = e(high)
        assert low<=-16<high<=0 and F(p)>=F(1,2**24) and H*F(p)<=F(101,100)
        term = lambda z:F(f(p*f(f(high-z)+c)))
        assert high==-c and term(0)==0 and term(-70)==TAU and 0<=c<=13
        for y in (x,1-x,rng.integers(0,2,H)):
            a,b = np.zeros(V,"<f4"),np.zeros(V,"<f4")
            a[coords+y],b[coords+1-y] = -70.,-70.
            match = int(np.count_nonzero(x==y))
            ka,kb = [F(scorer.score(z,raw,0)["kld"]) for z in (a,b)]
            assert ka==match*TAU and kb==(H-match)*TAU
            assert ka-kb==(2*match-H)*TAU
            fixtures.append(dict(matches=match,native_A=str(ka),native_B=str(kb)))
        return dict(upstream_sha256=wm["upstream_source_sha256"],writer_dll_sha256=wm["row_dll_sha256"],
                    scorer_dll_sha256=scorer.metadata["dll_sha256"],ucrt_sha256=wm["ucrtbase_sha256"],
                    compile_options=scorer.metadata["compile_flags"],source_header_bytes=raw[:4].tobytes().hex(),
                    exp_low_teacher=e(-128),exp_low_candidate_hex=e(-70).hex(),C_hex=c.hex(),lp_low_hex=low.hex(),
                    lp_high_hex=high.hex(),p_hex=p.hex(),mass=str(H*F(p)),good_term=str(term(0)),bad_term=str(term(-70)),
                    row_numerator_bits=(H*TAU.numerator).bit_length(),fixtures=fixtures)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--physical",action="store_true")
    parser.add_argument("--save",action="store_true")
    args=parser.parse_args()
    delta=2*LAMBDA*F(N+2,2**53-(N+2))
    results=dict(N=N,V=V,sign_coordinates=D,lambda_exact=str(LAMBDA),gamma=str(GAMMA),
                 exact_average=bound(F(0)),rounded_average=bound(delta),small=small_check())
    if args.physical:
        results["native"]=physical()
    data=json.dumps(results,indent=2)+"\n"
    if args.save:
        if not args.physical:
            raise ValueError("Commit full native provenance with the numerical certificate")
        (HERE/"certificate.json").write_bytes(data.encode())
    print(data)

