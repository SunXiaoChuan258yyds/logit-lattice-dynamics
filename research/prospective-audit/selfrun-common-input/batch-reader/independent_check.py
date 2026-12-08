"""Independent small exact support and decision checks. No live inference or network."""
import hashlib
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from itertools import combinations, product
import json
import math
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from screen import Envelope, decide, envelope, np
from decisions import partitions


def vertices(lo, hi, lowmass, highmass):
    # A vertex is a box corner or lies on a mass hyperplane with n-1 fixed coordinates.
    found = set()
    n = len(lo)
    for ix in product((0, 1), repeat=n):
        v = tuple((lo[j],hi[j])[s] for j,s in enumerate(ix))
        if lowmass <= sum(v) <= highmass and sum(v)>0:
            found.add(v)
        for j in range(n):
            for mass in (lowmass,highmass):
                free = mass - sum(v) + v[j]
                if lo[j] <= free <= hi[j] and mass>0:
                    found.add(v[:j]+(free,)+v[j+1:])
    return found


def support_cases():
    loads = [([0,1,1,2],[3,7,5,6],6,9), ([1,1,1],[2,3,4],8,8),
             ([0,0,0],[1,2,4],0,7), ([1,2,3],[1,2,3],6,6),
             ([1,0,1,1],[3,4,3,2],5,6)]
    cases = exact_extrema = interior_vertices = 0
    for lo,hi,l,u in loads:
        xs = vertices(lo,hi,l,u)
        interior_vertices += sum(any(x[j] not in (lo[j],hi[j]) for j in range(len(lo))) for x in xs)
        env = Envelope(np.array(lo,float),np.array(hi,float),l,u,sum(hi))
        for tpl in product((-3,0,2),repeat=len(lo)):
            for shift in (0,17,-21):
                vec = [v+shift for v in tpl]
                vals = [F(sum(a*b for a,b in zip(x,vec)),sum(x)) for x in xs]
                arr = np.array(vec,float)
                lower,upper = F(-env.support(-arr)),F(env.support(arr))
                assert lower <= min(vals) <= max(vals) <= upper
                cases += 1
                exact_extrema += 2
    assert interior_vertices>0
    return dict(boxes=len(loads),directions=cases,exact_extrema=exact_extrema,vertices_with_one_free_coordinate=interior_vertices)


def decimal_lp(row):
    z = [D.from_float(float(x)) for x in row]
    q = sum(x.exp() for x in z).ln()
    return [x-q for x in z]


def fixture_row(z, kind):
    m = max(z); floor = max(min(z),m-16)
    lp = np.array([float(x) for x in decimal_lp(z)], dtype="<f4")
    ids = np.argsort(-z,kind="stable")[:2]
    scale = np.float32((m-floor)/65535.)
    second = np.float32(floor-m - np.float32(float(-decimal_lp(z)[int(z.argmax())])))
    words = np.rint((z-floor)*np.float32(1/scale)).astype("u2") if scale else np.zeros(len(z),dtype="u2")
    if kind=="pure":
        return ids,lp[ids],np.float32(1-np.exp(lp[ids].astype(float)).sum())
    return float(scale),float(second),(words>>(12 if kind=="mixed" else 8)).astype("u1"),(ids,lp[ids]) if kind=="mixed" else None


def packet_cases():
    teacher = np.array([[0,0,-1,-2,-2,-3,-4,-4], [0]*8],dtype="<f4")
    x = np.array([[-1,2,-3,0,1,2,-7,-8],[-1,3,5,0,-2,-2,0,1]],dtype="<f4")
    arrays = {"fixed":x,"shifted":x+7,"reversed":x[:,::-1].copy(),"uniform":np.zeros_like(x)}
    names = sorted(arrays)
    menus = {"/".join(g):g for g in combinations(names,3)}
    norm = partitions(arrays)
    true = {}
    for a,b in combinations(names,2):
        contrasts = []
        for j,t in enumerate(teacher):
            tlp = decimal_lp(t)
            al,bl = decimal_lp(arrays[a][j]),decimal_lp(arrays[b][j])
            contrasts.append(sum(t.exp()*(y-x) for t,x,y in zip(tlp,al,bl)))
        true[a+"/"+b] = sum(contrasts)/len(contrasts)
    checks = 0
    for kind in ("pure","mixed","native"):
        for producer in (True,False):
            rows = [fixture_row(z,kind) for z in teacher]
            item = decide(kind,rows,arrays,menus,norm,producer)
            for stage in (item["first"],item):
                for k,(lo,hi) in stage["bounds"].items():
                    assert D.from_float(lo) <= true[k] <= D.from_float(hi), (kind,producer,k)
                    checks += 1
            if kind=="native":
                assert (envelope(kind,rows[0],8,producer) is not None) == producer
                assert envelope(kind,rows[1],8,producer) is None
            if kind=="mixed" and producer:
                from packets import OffsetHeaderBox
                bb=OffsetHeaderBox(*rows[0],True)
                assert bb.reason is None and len(bb.branches)==2
    # Small witness of the allocation performed before envelope() discards the branches.
    from packets import reader
    z = np.array([0]*7+[-1], dtype="<f4")
    tied = reader.HeaderBox("native", *fixture_row(z, "native"), True, True)
    assert len(tied.branches) == 7 and sum(b.size for b in tied.branches) == 56
    return dict(policies=6, screened_and_refined_pair_checks=checks, tied_native_fixture=dict(v=8, eligible=7, lower_entries=56))


def receipts():
    base=Path(__file__).resolve().parent
    raw=(base/"measured.json").read_bytes()
    joblist=json.loads(raw)["jobs"]
    dense=json.loads((base.parent/"service-trial/records/dense.json").read_bytes())["rows"]
    pairs=choices=0
    for job in joblist:
        ref=dense[:12] if job["panel"]=="early" else dense[12:]
        for policy,item in job["methods"].items():
            for key,(lo,hi) in item["bounds"].items():
                # Endpoints of independent per-row contrasts as exact dyadics.
                a,b=(sum(F(r["contrasts"][key][j]) for r in ref)/len(ref) for j in (0,1))
                assert F(lo)<=b and F(hi)>=a
                pairs+=1
            for menu,win in item["choices"].items():
                for other in menu.split("/"):
                    if other==win: continue
                    key="/".join(sorted((win,other)))
                    if win<other: upper=sum(F(r["contrasts"][key][1]) for r in ref)/len(ref)
                    else: upper=-sum(F(r["contrasts"][key][0]) for r in ref)/len(ref)
                    assert upper<=F(1,10000)
                choices+=1
            hasfallback="fallback_teacher" in item["stages"]
            assert hasfallback==bool(item["unresolved"])
    return dict(measured_sha256=hashlib.sha256(raw).hexdigest(),completed_jobs=len(joblist),
                dense_overlap_checks=pairs,independent_gamma_actions=choices)


if __name__=="__main__":
    with localcontext() as c:
        c.prec=80
        print(json.dumps(dict(exact=support_cases(),packet=packet_cases(),live=receipts()),indent=2))
