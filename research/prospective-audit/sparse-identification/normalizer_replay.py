"""Check public physical witness receipts and the explicit adversary against any randomized decision."""
import itertools
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent

def game(case,prior=None):
    rows=case["rows"]; n=len(case["names"]); m=len(rows)
    pairs=list(itertools.permutations(range(n),2))
    assert m>0 and len(set(r["id"] for r in rows))==m
    regret=[]
    for k,(a,b) in enumerate(pairs):
        worlds=[r["worlds"][k] for r in rows]
        assert all(w["pair"]==[a,b] and len(w["costs"])==n for w in worlds)
        assert all(len(w["row_sha256"])==64 and (w["shift"] is None or abs(w["shift"])<=.00025) for w in worlds)
        low=[math.nextafter(math.nextafter(math.fsum(w["costs"][i][0] for w in worlds),-math.inf)/m,-math.inf) for i in range(n)]
        high=[math.nextafter(math.nextafter(math.fsum(w["costs"][i][1] for w in worlds),math.inf)/m,math.inf) for i in range(n)]
        assert all(l<=h for l,h in zip(low,high))
        regret.append([max(0.,math.nextafter(x-min(high),-math.inf)) for x in low])
    det=min(max(row[i] for row in regret) for i in range(n))
    if prior is None:
        # Repeated best responses give an explicit prior; no solver optimality is needed.
        weights=[0]*len(regret); total=[0.]*n; scale=max(max(row) for row in regret)
        for j in range(4096):
            p=[math.exp(-(x-min(total))/(max(scale,1e-10)*math.sqrt(j+1))) for x in total]
            k=max(range(len(regret)),key=lambda t:sum(a*b for a,b in zip(p,regret[t])))
            weights[k]+=1;total=[x+y for x,y in zip(total,regret[k])]
    else:
        weights=prior
    assert len(weights)==len(pairs) and all(type(w)==int and w>=0 for w in weights) and sum(weights)==4096
    # Each multiplication, sum and division is rounded down; use exact rational arithmetic on saved binary64 bounds.
    from fractions import Fraction
    adv=min(sum(w*Fraction.from_float(row[a]) for w,row in zip(weights,regret))/sum(weights) for a in range(n))
    return dict(deterministic_lower=det,lottery_lower=max(0.,math.nextafter(float(adv),-math.inf)),prior4096=weights,
                changed_rows=[sum(r["worlds"][i]["shift"] is not None for r in rows) for i in range(len(pairs))])

if __name__=="__main__":
    import argparse
    from fractions import Fraction
    cert=json.loads((HERE/"head-distance.json").read_bytes())
    def q(k): return Fraction(cert[k])
    residual=q("inverse_residual")
    assert residual<1
    price=q("dual_residual")*q("B_inf")/(1-residual)
    lower=(q("dual_dot_abs")-price*q("target_max_abs"))/(q("dual_l1")+price)
    assert lower==q("alternate_lower_exact") and lower>Fraction("0.90306")
    assert q("observed_upper_exact")<Fraction("0.007909")
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("records",nargs="*",default=["normalizer.json","late.json"])
    for f in cli.parse_args().records:
        data=json.loads((HERE/f).read_bytes())
        for k,case in data["cases"].items():
            summary=game(case,data["summary"][k]["prior4096"])
            assert summary==data["summary"][k]
            print(k,summary["deterministic_lower"],summary["lottery_lower"])
