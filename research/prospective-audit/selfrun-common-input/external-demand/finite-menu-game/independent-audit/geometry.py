"""Check finite examples for the menu-witness statements. Uses no model/corpus data."""
from fractions import Fraction as F
from itertools import combinations
from math import cos,gcd,pi,sin
import json


def star(n):
    u=pi/(2*n)
    c=cos(u)
    s=(1/(2*c)+1/(c+cos(3*u)))/2
    pts=[(cos(2*pi*i/n),sin(2*pi*i/n)) for i in range(n)]
    step=(n-1)//2
    assert gcd(step,n)==1
    labels=[]
    for i,a in enumerate(pts):
        j=(i+step)%n
        b=pts[j]
        axis=tuple((y-x)/(2*c) for x,y in zip(a,b))
        projection=[sum(x*y for x,y in zip(p,axis)) for p in pts]
        edges=[(a,b) for a in range(n) for b in range(n) if s*(projection[b]-projection[a])>1]
        assert edges==[(i,j)] and s*c<1
        labels.append(edges[0])
    # Directed Hamilton cycle supplies no other directed subcycle.
    assert len({a for a,b in labels})==len({b for a,b in labels})==n
    return n


def multirow():
    # Mean logit coordinate is +/-1/2 or 0; r=4.5 gives a mean 1.5 loss on the selected edge.
    matrices=[]
    for i in range(3):
        m=[F(0)]*3
        m[i],m[(i+1)%3]=F(-1,2),F(1,2)
        matrices.append([-F(9,2)*mu/3 for mu in m])
    def risk(menu):
        return min(max(row[a]-min(row[b] for b in menu) for row in matrices) for a in menu)
    assert [risk(p) for p in combinations(range(3),2)]==[F(3,4)]*3
    assert risk((0,1,2))==F(3,2)
    return {"binary":["3/4"]*3,"triple":"3/2"}


def simplex(d):
    # Diagonal 0 and common off-diagonal regret C. Average over the k teachers in the menu
    # lower bounds the risk by C(1-1/k), attained by the uniform action.
    C=F(3) if d==1 else (F(d,d-1)+F(d+1,d))/2
    values=[C*(1-F(1,k)) for k in range(1,d+2)]
    assert all(x<=1 for x in values[:-1]) and values[-1]>1
    return [str(x) for x in values]


if __name__=="__main__":
    print(json.dumps({"odd_polygon_sizes":[star(h) for h in (3,5,7,9,15,31,63)],
                      "three_binary_positions":multirow(),
                      "randomized_simplex":{str(d):simplex(d) for d in range(1,6)}},indent=2))

