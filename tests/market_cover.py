"""Check the FP32 top-K cover construction against every graph on four vertices."""
from decimal import Decimal, localcontext
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from market_score import certificate_packet

def check(k):
    actual=np.array([2]*k+[1,-1],dtype="<f4")
    swapped=actual.copy()
    swapped[-2:]=actual[-2:][::-1]
    packet=certificate_packet(actual,k)
    if packet.tobytes()!=certificate_packet(swapped,k).tobytes():
        raise AssertionError("Witness did not preserve the physical packet")
    with localcontext() as ctx:
        ctx.prec=75
        e=Decimal(1).exp()
        z=k*e**2+e+1/e
        d=(e-1/e)/z
        denominator=1<<40
        assert all(int(w)==int(denominator*e**2/z) for w in packet["ticks"])
        u=1-sum(int(w) for w in packet["ticks"])/Decimal(denominator)
        assert d>Decimal(1)/(10*k) and u<2*d
        vertices=range(4)
        pairs=list(combinations(vertices,2))
        checks=0
        for graph in range(1,1<<len(pairs)):
            edges=[e for i,e in enumerate(pairs) if graph&(1<<i)]
            for reads in range(1<<len(vertices)):
                counts=[sum(bool(reads&(1<<v)) for v in edge) for edge in edges]
                # The real teacher sets every observed contrast to -d. Swapping
                # every unseen tail gives simultaneously attained contrast +d.
                attainable=max((-1-c+(2-c))*d for c in counts)
                outer=max((-1-c)*d+(2-c)*u for c in counts)
                for threshold in (Decimal(0),Decimal(1)/(10*k)):
                    assert (outer<=threshold)==all(counts)==(attainable<=threshold)
                checks+=1
    return checks
if __name__=="__main__":
    print(sum(check(k) for k in (1,512)),"graph and read-set combinations checked at both tolerances.")
