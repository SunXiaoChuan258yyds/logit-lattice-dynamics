"""Cross-check every printed menu by corpus minima and all rounding cells by difference constraints."""
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations,permutations
import json
from pathlib import Path
import struct
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
TABLE=HERE.parents[1]/"sources/grouped-decisions/fle-measurements.json"


@lru_cache(None)
def feasible_interval(box):
    # Arc u -> v means x_v - x_u <= constant + slope * gamma; strictness is separate.
    # Vertex 3 has coordinate zero. Shift invariance permits pinning this vertex.
    edges={}
    for i,(low,high) in enumerate(box):
        edges[3,i]=(high,0,False)
        edges[i,3]=(-low,0,False)
    edges[0,1]=(0,-1,True)
    edges[1,2]=(0,1,False)
    edges[2,0]=(0,1,False)
    lower=(Fraction(0),False)
    upper=None
    for length in (2,3,4):
        for ids in combinations(range(4),length):
            for rest in permutations(ids[1:]):
                loop=(ids[0],*rest,ids[0])
                arcs=[edges.get(pair) for pair in zip(loop,loop[1:])]
                if None in arcs:
                    continue
                const=sum(x[0] for x in arcs)
                slope=sum(x[1] for x in arcs)
                strict=any(x[2] for x in arcs)
                if slope==0:
                    if const<0 or const==0 and strict:
                        return None
                elif slope>0:
                    lower=max(lower,(Fraction(-const,slope),strict))
                else:
                    v=Fraction(-const,slope)
                    if upper is None or v<upper[0] or v==upper[0] and strict:
                        upper=(v,strict)
    assert upper is not None
    if lower[0]>upper[0] or lower[0]==upper[0] and (lower[1] or upper[1]):
        return None
    return lower,upper


def verify():
    from triangles import all_triangles, one_coordinate, strict_orders
    control=[[(x,x,x) for x in row] for row in [(2,1,0),(0,2,1),(1,0,2)]]
    assert all_triangles(control,range(3))=={7:[(2,4)]}
    assert strict_orders(control,range(3))==1
    report=json.loads((HERE/"summary.json").read_bytes())
    raw=TABLE.read_bytes()
    assert sha256(raw).hexdigest()==report["source_sha256"]
    rows=json.loads(raw)["records"]
    values=[[Decimal(row["kl_nat"][d]) for d in "EWK"] for row in rows]
    cells=[[tuple(int((v+i*Decimal(1).scaleb(v.as_tuple().exponent)/2)*100_000)
                  for i in (0,-1,1)) for v in row] for row in values]
    for label,entry in report["catalogues"].items():
        ids=tuple(i for i,row in enumerate(rows) if label=="all" or Decimal(row["size_decimal_GB"])<=120)
        seen=circuits=orders=0
        for tri in combinations(ids,3):
            seen+=1
            for triple in (tri,(tri[0],tri[2],tri[1])):
                for dims in permutations(range(3)):
                    domains=[]
                    ordered=True
                    for shift,dimension in enumerate(dims):
                        i,j,k=triple[shift:]+triple[:shift]
                        A,B,C=cells[i][dimension],cells[j][dimension],cells[k][dimension]
                        ordered &= B[1]<A[2] and B[1]<C[2] and C[1]<A[2]
                        generic=feasible_interval((A[1:],B[1:],C[1:]))
                        fast=one_coordinate(A,B,C)
                        expected=None if fast is None else ((Fraction(fast[0],2),fast[0]==0),(Fraction(fast[1],2),True))
                        assert generic==expected
                        domains.append(generic)
                    orders+=int(ordered)
                    if all(domains):
                        lo=max(w[0] for w in domains)
                        hi=min(w[1][0] for w in domains)
                        circuits+=int(lo[0]<hi)
        assert seen==entry["triangles"]["examined"] and circuits==entry["triangles"]["feasible"]==0
        assert orders==entry["triangles"]["strict_order_assignments"]==0
        pairs={}
        result=sha256()
        maximal=None
        count=0
        for size in range(1,len(ids)+1):
            for choices in combinations(ids,size):
                count+=1
                best_by_corpus=[min(cells[i][d][0] for i in choices) for d in range(3)]
                G,winner=min((max(cells[i][d][0]-best_by_corpus[d] for d in range(3)),i) for i in choices)
                if size==2:
                    pairs[choices]=G
                P=max((pairs[edge] for edge in combinations(choices,2)),default=0)
                if size>=3:
                    maximal=G-P if maximal is None else max(maximal,G-P)
                result.update(struct.pack("<H B ii",sum(1<<i for i in choices),winner,P,G))
        assert count==entry["denominator"] and maximal==entry["largest_printed_gap"][-1]
        assert result.hexdigest()==entry["printed_ledger_sha256"]
        print(label,"menus",count,"triangles",seen,"orientation/row assignments with strict orders",orders,
              "feasible with common gamma",circuits,"largest printed G-P",maximal)


if __name__=="__main__":
    verify()
