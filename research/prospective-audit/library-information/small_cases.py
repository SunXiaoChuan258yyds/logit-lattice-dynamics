"""Independent rational vertex enumeration of small affine fibers and widths."""
from fractions import Fraction as Q
from itertools import combinations, product
import math
from random import Random


def solve(a, b):
    n = len(a)
    mat = [list(map(Q, row)) + [Q(v)] for row,v in zip(a,b)]
    for i in range(n):
        pivot = next((j for j in range(i,n) if mat[j][i]),None)
        if pivot is None:
            return None
        mat[i],mat[pivot]=mat[pivot],mat[i]
        x = mat[i][i]
        mat[i] = [v/x for v in mat[i]]
        for j in range(n):
            if i != j:
                x = mat[j][i]
                mat[j] = [v-x*w for v,w in zip(mat[j],mat[i])]
    return [r[-1] for r in mat]


def vertices(a, b, lo, hi):
    m,k = len(a),len(a[0])
    for free in combinations(range(k),m):
        fixed = [i for i in range(k) if i not in free]
        square = [[row[i] for i in free] for row in a]
        for vals in product((lo,hi),repeat=len(fixed)):
            rhs = [v-sum(row[i]*t for i,t in zip(fixed,vals)) for row,v in zip(a,b)]
            x = solve(square,rhs)
            if x is not None and all(lo<=v<=hi for v in x):
                point = [0]*k
                for i,v in zip(free,x):
                    point[i]=v
                for i,v in zip(fixed,vals):
                    point[i]=v
                yield point


def main():
    rng = Random(723)
    runs = 0
    for k in range(2,7):
        for d in range(k):
            queries = [
                [[int(j==i) for j in range(k)] for i in range(d)],
                [[(j+1)**(i+1) for j in range(k)] for i in range(d)],
            ]
            for index, q in enumerate(queries):
                a = [[1]*k,*q]
                v = list(vertices(a,[0]*(d+1),-1,1))
                raw = max(sum(map(abs, row))/2 for row in v)
                for mass in (Q(0),Q(2,3),Q(k,2),Q(k)-Q(1,4),Q(k)):
                    observed = min(mass,k-mass,raw)
                    theory = min(mass,k-mass,(k-d)//2)
                    assert observed == theory if index==0 else observed >= theory
                    runs += 1
                p = [Q(rng.randint(1,19),20) for _ in range(k)]
                b = [sum(s*t for s,t in zip(r,p)) for r in a]
                points = list(vertices(a,b,0,1))
                distance=max(sum(abs(s-t) for s,t in zip(r,p))/2 for r in points)
                mass=sum(p)
                r = -(-mass.numerator//mass.denominator)
                first=sum(sorted(p,reverse=True)[r+d:])
                second=mass-sum(t*t for t in p)-sum(sorted((t*(1-t) for t in p),reverse=True)[:d+1])
                assert distance >= max(first,second)
                runs += 1
    print(f"{runs} exact tests passed for 2 to 6 coordinates, including caps, degeneracies and every d")
    pairs_checked = 0
    for s in range(1,7):
        signs = list(product((-1,1), repeat=s))
        for sigma,tau in product(signs,signs):
            # Use logits +/- log(2), hence B=4 log(2). Exponentials and
            # normalized probabilities are exact rationals. Any antipodal
            # pair has equal normalizers on the two sides.
            q = [Q(2)**(t*v) for t in tau for v in (1,-1)]
            qneg = [Q(2)**(-t*v) for t in tau for v in (1,-1)]
            assert sum(q)==sum(qneg)
            gap = math.fsum(math.log(float(q[2*j+(sigma[j]<0)]/qneg[2*j+(sigma[j]<0)]))
                            for j in range(s))/s
            predicted = 2*math.log(2)*sum(u*v for u,v in zip(sigma,tau))/s
            assert abs(gap-predicted)<1e-14
            assert (abs(sum(u*v for u,v in zip(sigma,tau)))==s)==(sigma==tau or sigma==tuple(-t for t in tau))
            pairs_checked+=1
    print(f"{pairs_checked} complementary-teacher/normalized-file comparisons checked")


if __name__=="__main__":
    main()

