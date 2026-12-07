"""Cost forecasts for fixed read orders. The forecast functions receive no future teacher observations."""
import argparse
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path
import hashlib
import json
import math

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ROOT = REPO/"results/market"
GRID = 1 << 40


def cube(path, cases, names):
    upper = np.zeros((len(cases), len(names), len(names)), dtype=np.int64)
    expected = set()
    with path.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            a, b = names.index(row["a"]), names.index(row["b"])
            i, k = cases.index(row["case"]), int(row["stratum"])
            key = i, k, min(a,b), max(a,b)
            assert key not in expected and 0 <= k < 8 and a != b
            expected.add(key)
            for j,h,endpoint in ((a,b,float(row["upper"])),(b,a,-float(row["lower"]))):
                upper[i,j,h] += math.ceil(endpoint*GRID)
    assert len(expected) == len(cases)*8*len(names)*(len(names)-1)//2
    return upper


def closure(bounds):
    c = bounds.copy()
    for k in range(len(c)):
        c = np.minimum(c, c[:,k,None] + c[None,k,:])
    if np.any(np.diag(c) < 0):
        raise ValueError("Infeasible observed score enclosures")
    return c


def at_horizon(open_upper, remaining, tau):
    """Return possible success, universal success in the projected difference-constraint set."""
    m = len(remaining)
    p, q = tau.numerator, tau.denominator
    scale = m+1
    magnitude = max(1, *(abs(int(x)) for x in open_upper.flat), *(abs(int(x)) for x in remaining.flat))
    if (2*m*magnitude*q + abs(p) + 1)*scale > 2**60:
        raise OverflowError("Use arbitrary-precision difference bounds for this scale")
    c = closure(open_upper)
    # For action a, y_a-y_b = -C_ba is attainable simultaneously for every b.
    possible = bool(np.min(np.max(q*(remaining - c.T), axis=1)) <= p)
    if not possible:
        return False, False
    if np.min(np.max(q*(remaining + c), axis=1)) <= p:
        return True, True
    # A strict integer-weight bound has uniform slack 1/(m+1) in a feasible graph.
    thresholds = (remaining*q - p)*scale - 1
    initial = c*(q*scale)
    def all_fail(matrix, rows):
        if not rows:
            return True
        rivals = {a: [b for b in range(m) if b != a and -matrix[a,b] <= thresholds[a,b]]
                  for a in rows}
        a = min(rows, key=lambda i:len(rivals[i]))
        for b in rivals[a]:
            limit = thresholds[a,b]  # impose y_b-y_a <= limit on the scaled variables
            child = matrix
            if limit < matrix[b,a]:
                child = np.minimum(matrix, matrix[:,b,None] + limit + matrix[None,a,:])
            if all_fail(child, rows - {a}):
                return True
        return False
    return True, not all_fail(initial, set(range(m)))


def forecast(upper_in_order, pilot, tau, memo=None, order=None):
    """T_s = first t>=s satisfying the oracle certificate. pilot has only the first s rows."""
    n, m = upper_in_order.shape[:2]
    s = len(pilot)
    zero = np.zeros((m,m), dtype=np.int64)
    known = np.sum(pilot,axis=0,dtype=np.int64) if s else zero.copy()
    remaining = upper_in_order[s:].sum(axis=0)
    mask = sum(1 << int(x) for x in order[:s]) if order is not None else 0
    earliest = None
    for t in range(s,n+1):
        key=(mask,) if s==0 and memo is not None and order is not None else None
        if key is None or key not in memo:
            possible, guaranteed = at_horizon(known, remaining, tau)
            if key is not None:
                memo[key]=(possible, guaranteed)
        else:
            possible, guaranteed = memo[key]
        if earliest is None and possible:
            earliest = t
        if guaranteed:
            assert earliest is not None
            return earliest,t
        if t<n:
            known = known + upper_in_order[t]
            remaining = remaining - upper_in_order[t]
            if order is not None:
                mask |= 1 << int(order[t])
    raise ArithmeticError("Every exact full-information vector must admit a winner")


def actual(outer, exact_upper, tau):
    """Enclose ideal first read using the retained outward enclosures on the original teacher."""
    u = outer.sum(axis=0)
    lo = u.copy()
    low_time = None
    for t in range(len(outer)+1):
        if low_time is None and tau.denominator*int(lo.max(axis=1).min()) <= tau.numerator:
            low_time = t
        if tau.denominator*int(u.max(axis=1).min()) <= tau.numerator:
            return low_time,t
        if t<len(outer):
            u = u + exact_upper[t]-outer[t]
            lo = lo-exact_upper[t].T-outer[t]
    raise ArithmeticError("Full read did not certify the winner")


def binary_witnesses(cases,names,order,outer,orig,tau):
    a,b = names.index("artemis"), names.index("unsloth")
    pair = list((a,b))
    select = lambda table:table[:,pair,:][:,:,pair][order]
    initial, original = select(outer), select(orig)
    other = np.zeros_like(original)
    seen=set()
    with (ROOT/"fp32-witness.csv").open(newline="",encoding="utf8") as f:
        for r in csv.DictReader(f):
            i = cases.index(r["case"])
            k=int(r["stratum"])
            assert (i,k) not in seen
            seen.add((i,k))
            other[i,0,1] += math.ceil(GRID*float(r["gap_upper"]))
            other[i,1,0] += math.ceil(-GRID*float(r["gap_lower"]))
    other=other[order]
    assert len(seen)==len(cases)*8
    def cost(replies):
        l,h=actual(initial,replies,tau)
        assert l==h
        return h
    result=[]
    for pilot in (0,3,5,7):
        alternate=np.concatenate((original[:pilot],other[pilot:]))
        # A second compatible completion deliberately keeps the aggregate gap small.
        # This is a retrospective feasible witness, never an input to forecast().
        original_point=(original[:,0,1]-original[:,1,0])/2
        alt_point=(other[:,0,1]-other[:,1,0])/2
        tail=len(cases)-pilot
        values=np.array([float(original_point.sum())])
        for gain in (alt_point-original_point)[pilot:]:
            values=np.r_[values,values+gain]
        best=int(np.abs(values).argmin())
        mixed=original.copy()
        for j in range(tail):
            if (best>>j)&1:
                mixed[pilot+j]=other[pilot+j]
        result.append(dict(pilot=pilot,outer_interval=list(forecast(initial,original[:pilot],tau)),
              original=cost(original),permuted_after_pilot=cost(alternate),near_tie=cost(mixed),
              near_tie_permuted_cases=[cases[int(order[pilot+j])] for j in range(tail) if (best>>j)&1]))
    return result


def test():
    rng=np.random.default_rng(527)
    count=0
    for m in (2,3):
        for j in range(150):
            y=rng.integers(-2,3,size=m)
            c=y[:,None]-y[None,:]+rng.integers(0,3,size=(m,m))
            np.fill_diagonal(c,0)
            r=rng.integers(0,4,size=(m,m))
            np.fill_diagonal(r,0)
            tau=Fraction(j%3, 2)
            factor=(m+1)*tau.denominator
            # Enumerate scaled potentials with the first coordinate zero.
            ranges=[range(-int(c[0,i])*factor,int(c[i,0])*factor+1) for i in range(1,m)]
            values=np.array([(0,*row) for row in product(*ranges)])
            diff=values[:,:,None]-values[:,None,:]
            valid=np.all(diff<=factor*c,axis=(1,2))
            certified=np.min(np.max(diff[valid]+factor*r,axis=2),axis=1)<=tau.numerator*(m+1)
            assert (bool(certified.any()),bool(certified.all()))==at_horizon(c,r,tau)
            count+=1
    print("Verified",count,"two- and three-action zones by direct potential enumeration.")


def run(draws, output):
    output.mkdir(parents=True, exist_ok=True)
    hashes={}
    for n in ("contrasts.csv","opened-bounds.csv","fp32-witness.csv"):
        hashes[n]=hashlib.sha256((ROOT/n).read_bytes()).hexdigest()
    with (ROOT/"contrasts.csv").open(encoding="utf8",newline="") as f:
        keys=[(r["case"],r["a"],r["b"]) for r in csv.DictReader(f)]
    cases=sorted({k[0] for k in keys})
    names=sorted({k[i] for k in keys for i in (1,2)})
    outer=cube(ROOT/"contrasts.csv",cases,names)
    exact=cube(ROOT/"opened-bounds.csv",cases,names)
    tau=Fraction(len(cases)*8*GRID,10000)
    widths=(outer+outer.transpose(0,2,1)).max(axis=(1,2))
    order=np.array(sorted(range(len(cases)), key=lambda i:(-int(widths[i]),cases[i])))
    rng=np.random.default_rng(20261208)
    orders=[order]+[rng.permutation(len(cases)) for _ in range(draws)]
    summaries={}; records=[]; memo={}
    pilots=(0,3,5,7)
    for i, sequence in enumerate(orders):
        u,o=outer[sequence],exact[sequence]
        lo,hi=actual(u,o,tau)
        assert lo==hi
        for s in pilots:
            low,high=forecast(u,o[:s],tau,memo,sequence)
            t=max(s,hi)
            assert low<=t<=high
            records.append(dict(order=i,pilot=s,lower=low,actual=t,upper=high))
    for s in pilots:
        rows=[r for r in records if r["pilot"]==s and r["order"]]
        if rows:
            summaries[s]={key:dict(min=min(r[key] for r in rows),median=float(np.median([r[key] for r in rows])),
                    mean=float(np.mean([r[key] for r in rows])),max=max(r[key] for r in rows))
                  for key in ("lower","actual","upper")}
            summaries[s]["upper_below_full"]=sum(r["upper"]<len(cases) for r in rows)
            summaries[s]["lower_above_eight"]=sum(r["lower"]>8 for r in rows)
            summaries[s]["mean_slack_below"]=float(np.mean([r["actual"]-r["lower"] for r in rows]))
            summaries[s]["mean_slack_above"]=float(np.mean([r["upper"]-r["actual"] for r in rows]))
    result=dict(protocol_sha256=hashlib.sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest(),input_sha256=hashes,
                cases=cases,candidates=names,order=[cases[i] for i in order],random_draws=draws,
                static=records[:len(pilots)],random=summaries,
                binary_same_packet=binary_witnesses(cases,names,order,outer,exact,tau))
    suffix="" if draws==1000 else "-smoke"
    (output/("results"+suffix+".json")).write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+"\n").encode())
    with (output/("orders"+suffix+".csv")).open("w",encoding="utf8",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
        wr.writeheader();wr.writerows(records)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws",type=int,default=1000)
    parser.add_argument("--output", type=Path, default=Path("reproduced/verification-cost/forecast"))
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        test()
    else:
        result = run(args.draws, args.output)
        print(json.dumps(result["static"], indent=2))
