"""Contrast bounds from the retained log probabilities without using the saved tail word."""
from decimal import Decimal, localcontext
from fractions import Fraction as F
from pathlib import Path
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"reachability-followup"))
from exact_replay import HI, LO, bounds_of_exp, range_out, total_and_mean

def tail_lower(mass,cap,costs):
    count=int(mass//cap)
    assert 0<=count<len(costs)
    return cap*sum(costs[:count])+(mass-count*cap)*costs[count]

def bound(row,eps):
    folder=HERE/"data"
    packet=(folder/(row+".qeval")).read_bytes()
    ii=np.frombuffer(packet[:1024],"<i8")
    lp=[Decimal.from_float(float(x)) for x in np.frombuffer(packet[1024:1536],"<f4")]
    # Never read bytes 1536..1539.
    cells=[(F(bounds_of_exp(LO.subtract(x,eps))[0]),F(bounds_of_exp(HI.add(x,eps))[1])) for x in lp]
    scale=10**24
    cells=[(F((l*scale).__floor__(),scale),F((u*scale).__ceil__(),scale)) for l,u in cells]
    a,b=[[Decimal.from_float(float(x)) for x in np.load(folder/(row+"-"+name+".npy"))] for name in ("bartowski","mradermacher")]
    za,zb=(total_and_mean(vals) for vals in (a,b))
    costs=[F(y-x) for x,y in zip(a,b)]
    ordered=[costs[i] for i in ii]
    remove=set(ii);rest=sorted(x for i,x in enumerate(costs) if i not in remove)
    low=max(F(0), 1-sum(c[1] for c in cells))
    high=min(F(1),1-sum(c[0] for c in cells));mid=(low+high)/2
    cap=min(c[1] for c in cells)
    assert 0<=low<=high<=cap*len(rest)
    def lower(top,tail):
        head=sum(min(l*v,u*v) for (l,u),v in zip(cells,top))
        return head+tail_lower(mid,cap,tail)-(high-low)*max(abs(tail[0]),abs(tail[-1]))/2
    left=lower(ordered,rest)+za[0]-zb[1]
    right=-lower([-v for v in ordered],[-v for v in reversed(rest)])+za[1]-zb[0]
    return range_out((left,right))

if __name__=="__main__":
    with localcontext(HI):
        result={e:bound("wiki-1733",Decimal(e)) for e in ("0.000001","0.0001")}
    assert F(result["0.0001"][0])>0
    print(json.dumps(result,indent=2))
