"""Check the finite-machine certificate and query separation using only the standard library."""
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent


def separating_pair(y,z,k,v):
    diff=[i for i in range(len(y)) if y[i]!=z[i]]
    eq=[i for i in range(len(y)) if y[i]==z[i]]
    a,b=[0]*len(y),[0]*len(y)
    for i in diff[:k]:
        a[i],b[i]=z[i],y[i]
    for i in eq[:max(0,k-len(diff))]:
        a[i],b[i]=(y[i]+1)%v,y[i]
    return a,b


def check():
    x=json.loads((HERE/"native-family.json").read_bytes())
    assert x["vocabulary"]==248320 and x["positions"]==512
    t={k:F(v) for k,v in x["terms"].items()}
    same=(x["vocabulary"]-1)*t["(0, 0)"]+t["(1, 1)"]
    other=(x["vocabulary"]-2)*t["(0, 0)"]+t["(1, 0)"]+t["(0, 1)"]
    assert same==F(x["same_kld"])==0 and other==F(x["different_kld"])==F(571137,2**45)
    assert other<F(1,10000) and (248320**512-1).bit_length()==x["exact_top_vector_bits"]==9176
    count=0
    for v,n in ((2,4),(3,3)):
        for y,z in combinations(product(range(v),repeat=n),2):
            for k in range(1,n+1):
                a,b=separating_pair(y,z,k,v)
                def excess(row):
                    return sum(int(p==t)-int(q==t) for p,q,t in zip(b,a,row))
                assert excess(y)==k and excess(z)<k
                count+=1
    return dict(distinguishing_queries=count,bits=x["exact_top_vector_bits"],one_mismatch_KLD=str(other))


if __name__=="__main__":
    print(check())
