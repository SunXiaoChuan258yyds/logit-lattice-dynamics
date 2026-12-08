"""Sharp paired fallback bounds given only four tally counts and equal block size."""
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb

# Each block is (mixed only, pure only, both, neither).
def compositions(n, dim=4):
    if dim == 1:
        yield (n,)
        return
    for first in range(n+1):
        for tail in compositions(n-first, dim-1):
            yield (first, *tail)


def checked(counts, m):
    if m < 1 or len(counts) != 4 or any(type(v) is not int or v<0 for v in counts):
        raise ValueError("Expected four nonnegative integer counts and a positive block size")
    if sum(counts) == 0 or sum(counts)%m:
        raise ValueError("Cannot form equally sized nonempty blocks")
    return sum(counts)//m


def full_upper(counts, m):
    n = checked(counts,m)
    a,b,t,w = counts
    slots = min(n,a,(a+t)//m)
    best = -n
    for x in range(slots+1):
        spent = max(x,m*x-t)
        safe = a-spent+w
        exposed = max(0,b-(m-1)*safe)
        forced_pure = (exposed+m-1)//m
        best = max(best,x-forced_pure)
    return best


def gain(row, k):
    a,b,t,_ = row
    return comb(a+t,k)-comb(b+t,k)


def identify(counts, m, k):
    """Optimize integer numerator and reconstruct both witnesses, without floating point."""
    n = checked(counts,m)
    if k<1 or k>m:
        raise ValueError("Batch size must be between one and the block size")
    options = [(r,gain(r,k)) for r in compositions(m)
               if all(v<=c for v,c in zip(r,counts,strict=True))]
    @lru_cache(None)
    def bounds(remaining):
        if not any(remaining):
            return (0,0,None,None)
        low = high = first = last = None
        for row,value in options:
            delta = tuple(c-v for c,v in zip(remaining,row,strict=True))
            if min(delta)<0:
                continue
            l,u,_,_ = bounds(delta)
            if low is None or value+l<low:
                low,first = value+l,row
            if high is None or value+u>high:
                high,last = value+u,row
        return low,high,first,last
    def witness(side):
        tally = counts
        rows = []
        while any(tally):
            row = bounds(tally)[side]
            rows.append(row)
            tally = tuple(c-v for c,v in zip(tally,row,strict=True))
        return rows
    lo,hi,_,_ = bounds(counts)
    extremes = [witness(2),witness(3)]
    bounds.cache_clear()
    for v,rows in zip((lo,hi),extremes,strict=True):
        assert len(rows)==n and tuple(map(sum,zip(*rows)))==counts and sum(gain(r,k) for r in rows)==v
    a,b,t,w = counts
    if k==m:
        assert (lo,hi)==(-full_upper((b,a,t,w),m),full_upper(counts,m))
    if k==1:
        assert lo==hi==a-b
    return dict(lower=lo,upper=hi,denominator=n*comb(m,k),witnesses=extremes)


def check_formula():
    """Enumerate all attainable joint tallies once per size with a forward recurrence."""
    checks = 0
    for m in range(1,7):
        rows = list(compositions(m))
        states = {(0,0,0,0):(0,0)}
        for n in range(1,7):
            new = {}
            for old,(l,u) in states.items():
                for row in rows:
                    counts = tuple(x+y for x,y in zip(old,row))
                    score = gain(row,m)
                    lo,hi = new.get(counts,(n,-n))
                    new[counts]=min(lo,l+score),max(hi,u+score)
            for (a,b,t,w),interval in new.items():
                assert interval==(-full_upper((b,a,t,w),m),full_upper((a,b,t,w),m))
            checks += len(new)
            states = new
    return checks


if __name__=="__main__":
    print("Exact paired tallies verified",check_formula())
