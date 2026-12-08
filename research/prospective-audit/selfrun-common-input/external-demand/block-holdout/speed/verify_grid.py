"""Exercise signed sums, 128-bit square carries and the fallback grid boundary on independent exact fixtures."""
from fractions import Fraction as F
from random import Random
from compiled import load_kernel,np,V
from score import attrs,si128

def test():
    rng=Random(57271);n=521
    z=np.array([rng.randrange(-1000,1001)/32 for _ in range(n)],dtype="<f4")
    w=np.array([rng.randrange(-5000,5001)/1024 for _ in range(n)],dtype="<f4")
    ids=np.array([0,7,219,520],dtype="<i4")
    y=np.array([8,2**32-1,3,77],dtype="<u4")
    fixtures=[(z,w,10),(w,z,10),
              (np.repeat(np.float32(2**30),n),np.repeat(np.float32(-(2**30)),n),30)]
    with load_kernel() as (dll,crt,_):
        for a,b,d in fixtures:
            out=np.empty(7,"<u8")
            dll.contrast(n,a.ctypes.data,b.ctypes.data,d,len(ids),ids.ctypes.data,y.ctypes.data,out.ctypes.data)
            u=[int((F(float(v))-F(float(q)))*(1<<d)) for q,v in zip(a,b)]
            assert si128(out[0],out[1])==sum(u)
            assert si128(out[2],out[3])==sum(int(v)*u[j] for j,v in zip(ids,y))
            assert int(out[4])+(int(out[5])<<64)+(int(out[6])<<128)==sum(x*x for x in u)
        assert int(out[6])>0
        a=np.zeros(V,"<f4");a[0]=np.nextafter(np.float32(0),np.float32(1))
        assert attrs(a,True,dll,crt)[0]==149
    print("Three exact integer fixtures, carry beyond 128 bits, full-width count, subnormal fallback guard passed.")
if __name__=="__main__":test()
