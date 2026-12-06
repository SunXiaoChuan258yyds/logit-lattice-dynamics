"""Sharp sensitivity of a fixed-document loss budget to conditional target shift."""
import argparse
import csv
from fractions import Fraction
import gzip
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUDGET = .002


def selective_radius(margins, drops):
    """Least mean replacement rate to exhaust the initial positive margin."""
    # These small fixed panels include ties at full replacement. Summing the
    # input floats as exact rationals preserves a tie under reordering.
    debt = sum(Fraction(float(value)) for value in margins)
    if debt <= 0:
        return 0.
    for full_rows, value in enumerate(sorted(drops, reverse=True)):
        drop = Fraction(float(value))
        if drop <= 0:
            return None
        if debt <= drop:
            return float((full_rows + debt / drop) / len(drops))
        debt -= drop
    return None


def partition(logp, score, tilt):
    """Return log partitions and means under the conditional exponential tilt."""
    logs = logp - tilt * score
    offset = np.max(logs, axis=1, keepdims=True)
    u = np.exp(logs-offset)
    mass = np.sum(u, axis=1)
    return offset[:, 0] + np.log(mass), np.einsum("ij,ij->i", u, score) / mass


def crossing(logp, d):
    sign = 1 if np.mean(np.einsum("ij,ij->i",np.exp(logp),d)) >= BUDGET else -1
    score = sign*(d-BUDGET)
    lower, upper = 0., 1.
    if np.mean(score.min(axis=1)) >= 0:
        raise ValueError("This empirical script expects a reachable strict change.")
    for _ in range(64):
        if partition(logp,score,upper)[1].mean() <= 0:
            break
        upper *= 2.
    else:
        raise ValueError("Cannot bracket the entropy projection.")
    # A positive derivative supports a tangent upper bound; the right bracket
    # provides a feasible replacement distribution and an independent primal bound.
    for _ in range(25):
        mid = (lower+upper)/2
        if partition(logp,score,mid)[1].mean() > 0:
            lower = mid
        else:
            upper = mid
    lz, lw = partition(logp,score,lower)
    rz, rw = partition(logp,score,upper)
    return sign, np.array([lower,upper]), np.column_stack([lz,lw,rz,rw])


def rescore(records):
    table = []
    for key in sorted({(v["model"],v["origin"]) for v in records}):
        subset = [v for v in records if (v["model"],v["origin"])==key]
        assert len(subset)==192 and len({(r["doc"],r["position"]) for r in subset})==192
        def vec(k):
            return np.array([float(v[k]) for v in subset])
        m = vec("kl")
        sign = 1 if m.mean() >= BUDGET else -1
        margins=sign*(m-BUDGET)
        drops = margins - vec("min_signed_margin")
        uniform = margins.mean()/drops.mean() if drops.mean()>0 else math.inf
        lo,hi = vec("tilt_lo")[0],vec("tilt_hi")[0]
        assert np.all(vec("tilt_lo")==lo) and np.all(vec("tilt_hi")==hi)
        left, right = vec("left_derivative").mean(),vec("right_derivative").mean()
        assert left >= -1e-11 and right <= 1e-11
        dual = -vec("left_logz").mean()
        primal = -hi*right-vec("right_logz").mean()
        assert primal >= dual-2e-12 and primal-dual<1e-6
        table.append(dict(model=key[0],origin=key[1],rows=len(subset),hard_ce=vec("hard").mean(),
                          kl=m.mean(),decision="above" if sign==1 else "below",
                          uniform_replacement=uniform if uniform<=1 else None,
                          selective_replacement=selective_radius(margins,drops),
                          entropy_lower=dual, entropy_upper=primal))
    return table


def extract(cache, folder):
    import hashlib
    from probe_rows import POSITIONS
    all_rows = []
    for model in ("14m","70m"):
        with np.load(cache/f"rows-{model}.npz",allow_pickle=False) as archive:
            raw = archive["scores"]
            z = raw.reshape(-1,raw.shape[-1]).astype(np.float64)
            y = archive["targets"].ravel()
            docs = archive["docs"]
        with gzip.open(ROOT/f"forecasts/coupling/{model}.csv.gz","rt") as f:
            recorded = {(r["doc"],int(r["position"])):r["row_sha"] for r in csv.DictReader(f)}
        positions = [(str(doc),int(position)) for doc in docs for position in POSITIONS]
        for i,key in enumerate(positions):
            assert hashlib.sha256(raw.reshape(z.shape)[i].tobytes()).hexdigest()==recorded[key]
        clean = z - z.max(axis=1,keepdims=True)
        logp = clean - np.log(np.exp(clean).sum(axis=1,keepdims=True))
        p = np.exp(logp)
        for origin in ("raw","weighted"):
            v = z if origin=="raw" else z-np.einsum("ij,ij->i",p,z)[:,None]
            _,e = np.frexp(np.abs(v))
            spacing=np.exp2(np.maximum(e.astype(int)-8,-133))
            qz=np.rint(v/spacing)*spacing
            qz-=qz.max(axis=1,keepdims=True)
            d=logp-qz+np.log(np.exp(qz).sum(axis=1,keepdims=True))
            sign, pair, traces=crossing(logp,d)
            lower=(sign*(d-BUDGET)).min(axis=1)
            for i,(doc,position) in enumerate(positions):
                a,b,c,h=traces[i]
                all_rows.append(dict(model=model,origin=origin,doc=doc,position=position,
                    kl=float(p[i]@d[i]),hard=float(d[i,y[i]]),min_signed_margin=lower[i],
                    tilt_lo=pair[0],tilt_hi=pair[1],left_logz=a,left_derivative=b,
                    right_logz=c,right_derivative=h))
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"rows.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(all_rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--row-cache",type=Path)
    ap.add_argument("--folder",type=Path,default=ROOT/"results/decision-radius")
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    if args.row_cache: extract(args.row_cache,args.folder)
    with (args.folder/"rows.csv").open(encoding="utf8") as f:
        table=rescore(list(csv.DictReader(f)))
    text=json.dumps(table,indent=2,allow_nan=False)+"\n"
    if args.write: (args.folder/"summary.json").write_bytes(text.encode("utf8"))
    else:
        reference=json.loads((args.folder/"summary.json").read_text())
        for actual,target in zip(table,reference,strict=True):
            for k,v in actual.items():
                if isinstance(v,float):
                    assert math.isclose(v,target[k],rel_tol=1e-10,abs_tol=1e-12),(k,v,target[k])
                else: assert v==target[k]
    print(text)


if __name__=="__main__":
    main()
