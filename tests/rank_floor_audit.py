"""Independent small cases for the post-hoc floor audit."""
import argparse
from collections import defaultdict
import csv
from decimal import Decimal, localcontext
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from rank_consumer import cached_kld_rows, encode_teacher
from rank_floor_audit import ball_upper, bounds_one_side, make_row


def test_floor_and_cells():
    with localcontext() as ctx:
        ctx.prec = 65
        for teacher, k in [([0, 0, -30, -32, -33], 2), ([2, -1, .5, -6, 1], 1)]:
            z = np.array(teacher, dtype=np.float32)
            ids, head = encode_teacher(z,k)
            zz = [Decimal.from_float(float(x)) for x in z]
            logz = sum(x.exp() for x in zz).ln()
            lp = [x-logz for x in zz]
            p = [x.exp() for x in lp]
            wh = [Decimal.from_float(float(x)).exp() for x in head]
            threshold = Decimal.from_float(float(np.float32(-1e-7)))
            wt = (1-min(sum(wh),threshold.exp()))/(len(z)-k)
            w = [wt]*len(z)
            for i,x in zip(ids,wh):
                w[i]=x
            exact = sum(wi*(wi.ln()-li) for wi,li in zip(w,lp))
            raw = cached_kld_rows(ids,head,z,len(z))
            r = make_row(z.astype(float),ids,head,np.nextafter(float(logz),np.inf),raw)
            assert Decimal.from_float(r['F_up']) >= exact
            assert all(lo <= float(p[i]) <= hi for i,lo,hi in zip(ids,r['lo'],r['hi']))
            assert all(float(p[i]) <= r['hi'][-1] for i in range(len(z)) if i not in ids)
            rho = r['F_up']/r['mass_lo']-np.log(r['mass_lo'])+1e-12
            d = np.array([-.25,.4,1.,-.2,.1])
            truth = sum(Decimal.from_float(float(x))*y for x,y in zip(d,p))
            for bound in bounds_one_side(d,r,np.array([rho])).values():
                assert Decimal.from_float(float(bound[0])) >= truth


def test_binary_reverse_kl():
    # On two atoms the endpoint solves a scalar Bernoulli relative-entropy equation.
    for a1 in (.12,.5,.82):
        a=np.array([a1,1-a1])
        rho=.2
        low,high=a1,1-1e-14
        for _ in range(70):
            m=(low+high)/2
            if np.sum(a*np.log(a/[m,1-m])) > rho:
                high=m
            else:
                low=m
        upper=ball_upper(np.array([1.,0.]),a,0.,[rho])[0]
        assert high-1e-13 <= upper <= high+1e-8


def check_native(cache, results, independent_pairs):
    """Check stored upper floats using decimal reconstruction on 3 complete rows."""
    teacher = np.load(cache/"scores-teacher.npy", mmap_mode="r")
    tested = []
    with localcontext() as ctx:
        ctx.prec = 65
        threshold = Decimal.from_float(float(np.float32(-1e-7)))
        for i in (0,17,191):
            z = [Decimal.from_float(float(v)) for v in teacher[i]]
            logz = sum(v.exp() for v in z).ln()
            for k in (512,8192,32768):
                ids, head = encode_teacher(teacher[i], k)
                heads = [Decimal.from_float(float(v)) for v in head]
                codes = {v:v.exp() for v in set(heads)}
                mass = sum(codes[v] for v in heads)
                tail = (1-min(mass,threshold.exp()))/(len(z)-k)
                sum_tail_z = sum(z)-sum(z[n] for n in ids)
                exact = sum(codes[v]*(v-z[n]+logz) for n,v in zip(ids,heads))
                exact += tail*((len(z)-k)*(tail.ln()+logz)-sum_tail_z)
                raw = np.fromfile(results/f"upward-floor-k{k}.f32",dtype="<f4")
                diff = Decimal.from_float(float(raw[i])) - exact
                assert diff >= 0,(i,k,diff)
                tested.append(float(diff))
    by_pair=defaultdict(list)
    with independent_pairs.open() as f:
        for row in csv.DictReader(f):
            by_pair[row["A"],row["B"]].append(float(row["gap"]))
    with (results/"pairs.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==240
    max_delta=max(abs(float(r["full_gap"])-np.mean(by_pair[r["candidate_A"],r["candidate_B"]]))
                  for r in rows)
    assert max_delta < 1e-12
    print(f"9 native upper-floor slacks [{min(tested):.8g}, {max(tested):.8g}]; "
          f"largest mean difference to separate scorer {max_delta:.3g}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true", help="also check complete native fixtures")
    args=parser.parse_args()
    test_floor_and_cells()
    test_binary_reverse_kl()
    if args.native:
        root=Path(__file__).resolve().parents[1]
        check_native(root/"build/native-ranking",root/"results/rank-floor",
                     root/"results/candidate-ranking/pairs.csv")
    print("floor writer and interval checks passed")
