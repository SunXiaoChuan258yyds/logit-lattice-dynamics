"""Small exact design checks and a pinned scalar-writer indistinguishability witness."""
from fractions import Fraction as F
from itertools import combinations, permutations
import json
import math
import os
from pathlib import Path
import sys

from decision import crossing,value
from input import HERE,ROOT


def small():
    reference=0
    exact_events=0
    for pop in ([13,13,13,19,30], [13,18,30,30], [30]*4, [13]*4):
        perms=set(permutations(pop))
        crossed=0
        for order in perms:
            hit=False
            for j in range(1,len(order)+1):
                vals=order[:j]
                for t in range(sum(vals)+13*(len(pop)-j),sum(vals)+30*(len(pop)-j)+1):
                    for side in ("above","below"):
                        capital=F(1)
                        past=0
                        for k,x in enumerate(vals):
                            mu=F(t-past,len(pop)-k)
                            if side=="below":fac=1 if mu==30 else F(1,10)+F(9,10)*(30-x)/(30-mu)
                            else:fac=F(1,10)+F(9,10)*x/mu
                            past+=x
                            capital*=fac
                        assert crossing(vals,t,len(pop),30,side)==(capital>=40)
                        if t==sum(pop) and capital>=40:hit=True
                        reference+=1
            crossed+=int(hit)
        assert F(crossed,len(perms))<=F(1,20)
        exact_events+=crossed
    for q in (23,101):
        for e in range(1,2*q+1):
            for k in range(1,11):
                g=value("convert",q,e,k)
                lag=value("wait",q,e,k)
                for c in (0,1,8,13,1000):
                    assert ((g-c>lag)==(q-e>max(F(c),F(q+c,k))))
    n,h=18,5
    def enumerate_paths(used,high,left,right):
        remaining=n-used
        hi=h-high
        if max(left,right)>=40:return math.comb(remaining,hi)
        if not remaining:return 0
        mu=F(hi*30+(remaining-hi)*13,remaining)
        hit_count=0
        for x,count in ((13,remaining-hi),(30,hi)):
            if count==0:continue
            a=1 if mu==30 else F(1,10)+F(9,10)*(30-x)/(30-mu)
            b=F(1,10)+F(9,10)*x/mu
            hit_count+=enumerate_paths(used+1,high+int(x==30),left*a,right*b)
        return hit_count
    paths=math.comb(n,h)
    rare=enumerate_paths(0,0,F(1),F(1))
    assert 0<rare and F(rare,paths)<=F(1,20)
    return dict(exact_products_checked=reference,first_small_cases_ever_crossed=exact_events,
                rare_crossing_example=dict(N=n,high=h,distinct_orders=paths,ever_crossed=rare,
                exact_two_direction_false_crossing_rate=str(F(rare,paths))))


def fixture(v=8192,context=4,chunks=1000):
    import numpy as np
    from pilot_eval import archive
    sys.path.insert(0,str(HERE.parents[1]/"native-sufficiency"))
    from native_oracle import SOURCE,ZIG,subset
    sys.path.insert(0,str(ROOT/"research/prospective-audit/native/orbits"))
    from check_cpp_writer import compiled_writer
    n,k=chunks*(context-context//2-1),3
    rng=np.random.default_rng(42870)
    words=rng.integers(1,4001,size=v)
    words[0]=0
    words[1:17]=65535
    low=-16*(1-words.astype("<f4")/65535)
    high=low/16
    with compiled_writer(SOURCE,ZIG) as (writer,metadata):
        a,b=writer(low).tobytes(),writer(high).tobytes()
    assert a[8:]==b[8:] and a[:8]!=b[:8]
    f=len(archive.pack_row(a))
    assert f==len(archive.pack_row(b))
    e1=len(archive.pack_row(archive.retained(a,0,v)[0]))
    e2=len(archive.pack_row(archive.retained(b,0,v)[0]))
    assert e1<e2==f
    C=9+20+4*context*chunks+104
    q=C+n*f
    gain=lambda s:k*s*(e2-e1)-q
    s=q//(k*(e2-e1))
    assert 0<=s<n and gain(s)<0<gain(s+1)
    Epos=q-(s+1)*(e2-e1)
    a2,v1=-gain(s),value("convert",q,Epos,k)-value("wait",q,Epos,k)
    assert a2>0 and v1>0
    h=__import__("hashlib").sha256
    return dict(vocabulary=v,context=context,chunks=chunks,N=n,K=k,full_row=f,effective_low_row=e1,
                effective_high_row=e2,boundary_count=s,Q=q,G_negative=gain(s),G_positive=gain(s+1),
                wait_loss_positive=v1,differing_rows=1,cap=256,miss_probability=str(F(n-256,n)),
                lower_regret_excluding_pilot=str(F(n-256,n)*F(a2*v1,a2+v1)),
                source_sha256=metadata["upstream_source_sha256"],writer_dll_sha256=metadata["row_dll_sha256"],
                ucrt_sha256=metadata["ucrtbase_sha256"],native_rows=[h(a).hexdigest(),h(b).hexdigest()],
                identical_code_payload_sha256=h(a[8:]).hexdigest())


if __name__=="__main__":
    if "--small-only" in sys.argv:
        print(json.dumps(small(),indent=2))
        raise SystemExit(0)
    from pilot_eval import bind
    bind()
    result=dict(small=small(),native=fixture(),native_at_public_dimensions=fixture(248320,512,128))
    print(json.dumps(result,indent=2))
    if "--save" in sys.argv:
        (HERE/"independent-checks.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
