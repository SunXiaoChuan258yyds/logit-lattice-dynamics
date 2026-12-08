"""Independent audit of the two deterministic-writer rates. No project module imports."""
import ctypes
from decimal import Decimal as D, getcontext
from fractions import Fraction as Q
import hashlib
import itertools
import math
import os
from pathlib import Path

getcontext().prec=78
V,N=248320,147838
H=V//2
f32=lambda x: ctypes.c_float(float(x)).value
crt=ctypes.CDLL("ucrtbase.dll")
crt.expf.argtypes=[ctypes.c_float];crt.expf.restype=ctypes.c_float
crt.log.argtypes=[ctypes.c_double];crt.log.restype=ctypes.c_double


def log2(x):
    return D(x).ln()/D(2).ln()


def type_log(m):
    # Robbins brackets log(V!). Only the two small multiplicity-factorials
    # enter the denominator. The rational pi bounds suffice to fix the floor.
    k,hi=divmod(V,m)
    den=D(hi)*D(math.factorial(k+1)).ln()+D(m-hi)*D(math.factorial(k)).ln()
    x=D(V);base=(x+D(".5"))*x.ln()-x-den
    lo=(base+(D(2)*D("3.14159265358979323846264")).ln()/2+1/(12*x+1))/D(2).ln()-D("1e-60")
    up=(base+(D(2)*D("3.14159265358979323846265")).ln()/2+1/(12*x))/D(2).ln()+D("1e-60")
    assert int(lo)==int(up)
    # Cross-check the floor by prime valuations and a balanced integer product.
    sieve=bytearray([1])*(V+1)
    for p in range(2,math.isqrt(V)+1):
        if sieve[p]:sieve[p*p::p]=bytes((V-p*p)//p+1)
    def valuation(n,p):
        total=0
        while n:
            n//=p
            total+=n
        return total
    powers=[]
    for p in range(2,V+1):
        if sieve[p]:
            exponent=valuation(V,p)-hi*valuation(k+1,p)-(m-hi)*valuation(k,p)
            assert exponent>=0
            if exponent:powers.append(p**exponent)
    while len(powers)>1:
        powers=[powers[j]*powers[j+1] for j in range(0,len(powers)-1,2)]+(powers[-1:] if len(powers)%2 else [])
    assert powers[0].bit_length()-1==int(lo)
    return lo,up


def teacher(m):
    # Source expressions evaluated in binary32 at every assignment, including
    # the integer-conversion routine. Partition is summed as exact integer ticks.
    levels=[f32(j/(m-1)) for j in range(m)]
    weights=[]
    for z in levels:
        w=Q(crt.expf(f32(z-1)))
        assert w>=Q(1,4) and (w*2**25).denominator==1
        weights.append(int(w*2**25))
    counts=[V//m+int(j<V%m) for j in range(m)]
    total=sum(c*w for c,w in zip(counts,weights))
    assert total<2**53
    minimum=f32(-1-f32(crt.log(total/2**25)));scale=f32(1/65535)
    words=[int(f32(f32(f32(1/scale)*z)+12582912)-12582912) for z in levels]
    assert words==sorted(set(words)) and words[0]==0 and words[-1]==65535
    lp=[f32(f32(scale*q)+minimum) for q in words]
    mass=[Q(crt.expf(x)) for x in lp]
    assert min(lp)>-16 and all(a<b for a,b in zip(mass,mass[1:]))
    return counts,lp,mass


def unrestricted():
    counts,lp,p=teacher(65536)
    ln=f32(crt.log(V-1));delta=2**45
    assert crt.expf(-delta)==0
    # Large-logit replacement is an exact exponent shift of the native weight.
    offsets=[]; ordinary=[]
    for ell,w in zip(lp,p):
        a=Q(f32(float(w)*f32(ell+ln)))
        b=Q(f32(float(w)*f32(f32(ell+delta)+ln)))
        assert b==w*delta
        offsets.append(b-a);ordinary.append(abs(a))
    sep=min(y-x for x,y in zip(offsets,offsets[1:]))
    # Bound arbitrary scalar accumulation through an absolute half-ULP guard.
    # The unique suppressed term and all ordinary terms together stay below
    # 2^28 even with all increase from the guard itself.
    n=Q(V)
    max_special=max(p)*delta+n*max(ordinary)
    e_row=n*Q(1,2**26)
    assert max_special+e_row<2**28
    # Mean of signed total includes one large row; ordinary off-row scores
    # have magnitude below 2 each (also after rounding).
    normal=f32(crt.log(V))
    assert n*max(abs(Q(f32(float(w)*f32(e+normal)))) for w,e in zip(p,lp))*(1+Q(V,2**53-V))<2
    abs_total=max_special+e_row+2*(N-1)
    assert abs_total+N*Q(1,2**26)<2**28
    error_mean=Q(N,2**26)/N+Q(1,2**41)  # final mean < 2048
    gap=(sep-2*e_row)/N-2*error_mean
    assert gap>Q(8712,10**6)
    floor=int(type_log(65536)[0]); assert floor==3819279
    return floor,N*floor,float(sep),float(gap)


def bounded():
    counts,lp,p=teacher(2048);mass=sum(k*w for k,w in zip(counts,p))
    sep=min(y-x for x,y in zip(p,p[1:]))
    lo=96*p[0]/(p[0]+p[-1])
    assert lo-Q(1,32768)>25 and 96-lo+Q(1,32768)<71
    E=max(crt.expf(-i/16384) for i in range(25*16384,71*16384+1))
    # Every partial sum is below 2^17 by induction using the displayed bound.
    # Its half ULP is therefore at most 2^-37. With H unit terms the sum is >=H.
    top=H*(1+Q(E))+V*Q(1,2**37)
    assert top<2**17 and crt.expf(0)==1
    x=float(H);last=math.nextafter(float(top),math.inf);C=f32(crt.log(x));nn=0
    while x<=last:
        assert f32(crt.log(x))==C
        x=math.nextafter(x,math.inf);nn+=1
    assert C==11.729326248168945
    rho=Q(1,10)
    # Hamming volume via generating function (1+(m-1)x)^n / x^d.
    m=2048;xx=D(1)/(9*(m-1))
    vol=log2(1+(m-1)*xx)-D(".1")*log2(xx)+D("1e-63")
    rate=D(int(type_log(m)[0]))/V-vol-D("1e-62")
    assert rate>D("9.3916177156") and int(rate*N*V)==344776919155
    # Independent absolute rounding on native multiply and both addends.
    # Products may be signed. All nonzero products here are normal.
    eexpr=Q(1,2**19)+Q(1,2**18)+Q(72,2**24)
    gV=Q(V,2**53-V);gN=Q(N+2,2**53-N-2)
    error=mass*eexpr+mass*73*gV+mass*73*(1+gV)*gN
    gap=96*V*rho*sep/8-mass/32768-2*error
    assert gap>Q(2907920792,10**13)
    return float(rate),int(rate*N*V),float(top),nn,C,float(gap),float(gap/2)


def small_geometry():
    r=list(set(itertools.permutations((0,0,1,2,3,3))))
    weak=1
    for ix,x in enumerate(r):
        for y in r[:ix]:
            assert any((x[i]-x[j])*(y[i]-y[j])<0 for i in range(6) for j in range(i))
            d=sorted((a-b for a,b in zip(x,y)),reverse=True)
            weak=min(weak,Q(sum(d[:3]),sum(map(abs,d))))
    assert weak>=Q(1,4)
    # Geometric factor 1/4 is approached by one positive and many equal negatives.
    for k in (2,3,100):
        d=sorted([2*k-1]+[-1]*(2*k-1),reverse=True)
        assert Q(sum(d[:k]),sum(map(abs,d)))==Q(k,4*k-2)
    return len(r),float(weak)


if __name__=="__main__":
    binary=Path(os.environ["SystemRoot"])/"System32/ucrtbase.dll"
    assert hashlib.sha256(binary.read_bytes()).hexdigest()=="dedb7611e1abc1ff3852dcac3d4c93a048d729e25b061973b9969f22698f14ca"
    assert crt.fegetround()==0 and crt._controlfp(0,0)==0x8001f
    print("unrestricted floor/total/step/gap",unrestricted())
    print("bounded rate/total/partition-upper/log-inputs/f32-log/gap/half",bounded())
    print("six-coordinate ordered assignments/minimum top-half ratio",small_geometry())
