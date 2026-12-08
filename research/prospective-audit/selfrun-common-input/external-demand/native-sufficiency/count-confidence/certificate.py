"""Candidate-only confidence arithmetic. All finite-machine errors and interval endpoints are outward."""
from fractions import Fraction as F
from functools import lru_cache
from math import isqrt

from wire import MASS_UNIT, Q, np
from evaluate import exact, ticks

U32=F(1,2**24)
TINY=F(1,2**150)
F32MAX=F(float(np.finfo(np.float32).max))
GAMMA=F(1,10000)


def guard(n):
    return F(n,2**53-n)


def error_terms(endpoint,lo,hi,c,m,v):
    left,right=F(-16),F(endpoint)
    lo,hi,c=F(lo),F(hi),F(c)
    if m>0 and right<=left:
        raise ValueError("Positive mass requires a nonempty active interval")
    b1=max(abs(left-hi),abs(right-lo))
    b2=max(abs(left-hi+c),abs(right-lo+c))
    e1=U32*b1+TINY
    e2=U32*(b2+e1)+TINY
    h=b2+e1+e2
    if max(b1,b2+e1,m*h)>F32MAX:
        raise ValueError("Finite native FP32 operations cannot be guaranteed on these inputs")
    abs_sum=m*h*(1+U32)+v*TINY
    row=m*(e1+e2+U32*h)+v*TINY+guard(v)*abs_sum
    return row,(1+guard(v))*abs_sum


def sum_int(a):
    if a.dtype!=object and len(a)*int(np.max(np.abs(a),initial=0))<2**62:
        return int(a.sum(dtype="i8"))
    return sum(map(int,a))


def squared_norm(a):
    # Split signed grid coefficients in base 2^14; every pair of digit dot products fits int64.
    if a.dtype==object:
        return sum(int(z)**2 for z in a)
    digits=[]
    while int(np.max(np.abs(a),initial=0))>=2**14:
        a,digit=np.divmod(a,2**14)
        digits.append(digit)
    digits.append(a)
    if len(a)*2**28>=2**62:
        raise ValueError("Too many terms for exact split-dot accumulator")
    return sum((int(np.dot(x,y))*(1 if i==j else 2)) << (14*(i+j))
               for i,x in enumerate(digits) for j,y in enumerate(digits[:i+1]))


def row_stats(za,zb,row,v,endpoint,normalizer):
    if za.shape!=(v,) or zb.shape!=(v,):
        raise ValueError("Entire vocabulary required")
    _,_,mass,ids,y,_=row
    m=F(mass,MASS_UNIT)
    ca,cb=normalizer(za),normalizer(zb)
    if not np.isfinite([ca,cb]).all():
        raise ValueError("Finite normalizers required")
    amin,amax,bmin,bmax=map(float,(za.min(),za.max(),zb.min(),zb.max()))
    terms=[error_terms(endpoint,lo,hi,c,m,v) for lo,hi,c in ((amin,amax,ca),(bmin,bmax,cb))]
    d=0
    for z in (za,zb):
        nonzero=z[z!=0]
        if len(nonzero):
            d=max(d,min(149,24-int(np.frexp(nonzero)[1].min())))
    a,b=ticks(za,d),ticks(zb,d)
    u=b-a   # ticks() uses signed int64 only when absolute input is < 2^61
    unit=1<<d
    total=F(sum_int(u),unit)
    squares=F(squared_norm(u),unit**2)
    paid=F(sum(int(count)*int(z) for count,z in zip(y,u[ids])),unit)
    num=sum(map(int,y))
    means={"vocabulary_mean":total/v,"midranges":(F(bmin)+F(bmax)-F(amin)-F(amax))/2}
    stats={}
    for label,c in means.items():
        estimate=m*(F(ca)-F(cb)+c)+(paid-num*c)/Q
        norm2=squares-2*c*total+v*c*c
        assert norm2>=0
        stats[label]=(estimate,norm2)
    assert stats["vocabulary_mean"][1]<=stats["midranges"][1]
    return stats,sum(r for r,_ in terms),sum(abs_col for _,abs_col in terms)


def log_upper(x):
    # atanh expansion after exact power-of-two reduction. All discarded positive terms are bounded.
    def series(y):
        z=(y-1)/(y+1)
        k=32
        return 2*(sum(z**(2*j+1)/(2*j+1) for j in range(k))+
                  z**(2*k+1)/((2*k+1)*(1-z*z)))
    x=F(x)
    if x<1:
        raise ValueError("Upper bound expects x >= 1")
    k=0
    while x>=2:
        x/=2
        k+=1
    return k*series(F(2))+series(x)


@lru_cache(None)
def factor(family):
    return log_upper(40*family)/(2*Q**2)


def sqrt_upper(x):
    if x==0:
        return F(0)
    grid=10**18
    return F(isqrt((x.numerator*grid**2)//x.denominator)+1,grid)


def interval(point,norm2,machine,n,family):
    noise=sqrt_upper(norm2*factor(family))/n
    radius=noise+machine
    left,right=point-radius,point+radius
    strict="A" if right<0 else "B" if left>0 else None
    eligible=[key for key,ok in (("A",right<GAMMA),("B",left>-GAMMA)) if ok]
    choose=("B" if point>0 else "A") if len(eligible)==2 else eligible[0] if eligible else None
    return dict(sampling_radius=exact(noise),lower=exact(left),upper=exact(right),strict_winner=strict,
                gamma_eligible=eligible,gamma_choice=choose)


def scope(rows):
    n=len(rows)
    eps=sum(row[1]+guard(n+2)*row[2] for row in rows)/n
    methods={}
    for label in ("vocabulary_mean","midranges"):
        point=sum(row[0][label][0] for row in rows)/n
        norm2=sum(row[0][label][1] for row in rows)
        methods[label]=dict(estimate=exact(point),sum_squared_coefficients=exact(norm2),
                            intervals={str(m):interval(point,norm2,eps,n,m) for m in (1,14,28)})
    return dict(rows=n,machine_guard=exact(eps),methods=methods)

