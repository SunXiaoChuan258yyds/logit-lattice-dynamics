"""Post-hoc decision intervals for the fixed-head SmolLM2 benchmark."""
import argparse
import csv
from decimal import Decimal, localcontext
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from rank_consumer import _logsumexp, cached_kld_rows, encode_teacher
from rank_moments import bounds
from rank_native_gguf import digest_file


ROOT = Path(__file__).resolve().parents[1]
KS = (512, 8192, 32768)
ETA = 1e-4
U = 2.0**-53


@lru_cache(maxsize=65536)
def exp_number(x):
    with localcontext() as ctx:
        ctx.prec = 50
        return float(Decimal.from_float(float(x)).exp())


def log_number(x):
    with localcontext() as ctx:
        ctx.prec = 50
        return float(Decimal.from_float(float(x)).ln())


def lse_bounds(rows):
    parts = [bounds(rows[i:i+8].astype(float))[2:] for i in range(0, len(rows), 8)]
    return tuple(np.concatenate(v) for v in zip(*parts))


def code_parameters(head):
    codes, idx = np.unique(head, return_inverse=True)
    bits = codes.view(np.uint32) >> np.uint32(16)
    # Head logs in this panel are negative normal BF16 with finite neighbours.
    if np.any(codes >= 0) or np.any(codes < -200):
        raise ValueError("this bounded-panel audit requires head logs in [-200, 0)")
    prev = ((bits + np.uint32(1)) << np.uint32(16)).view(np.float32).astype(float)
    after = ((bits - np.uint32(1)) << np.uint32(16)).view(np.float32).astype(float)
    left = np.nextafter((codes.astype(float)+prev)*.5 - ETA, -np.inf)
    right = np.nextafter((codes.astype(float)+after)*.5 + ETA, np.inf)
    def evaluate(values):
        return np.array([exp_number(float(x)) for x in values])[idx]
    return (evaluate(codes), np.nextafter(evaluate(left), -np.inf),
            np.nextafter(evaluate(right), np.inf))


def make_row(teacher, ids, head, lz_hi, raw_floor):
    """Outward mass enclosures and an upper 4-byte version of the real self-score."""
    v, k = len(teacher), len(ids)
    head_w, lower, upper = code_parameters(head)
    gamma = 4*v*U
    H = head_w.sum()
    cut_value = float(np.float32(-1e-7))
    guard = float(-np.expm1(cut_value))
    with localcontext() as ctx:
        ctx.prec = 50
        cut = Decimal.from_float(cut_value)
        guard_lo = np.nextafter(float(Decimal(1)-cut.exp()), -np.inf)
        guard_hi = np.nextafter(float(Decimal(1)-cut.exp()), np.inf)
    # Each nearest binary64 exp has a neighbouring-double enclosure.
    # The gamma factor covers these coordinate errors and any addition tree.
    total_lo, total_hi = H*(1-gamma), H*(1+gamma)
    n = v-k
    tail_lo = np.nextafter(max(guard_lo, np.nextafter(1-total_hi, -np.inf))/n, -np.inf)
    tail_hi = np.nextafter(max(guard_hi, np.nextafter(1-total_lo, np.inf))/n, np.inf)
    tail_w = max(guard, 1-H)/n
    w = np.full(v, tail_w)
    w[ids] = head_w
    mass = H+n*tail_w
    mass_lo = max(1., np.nextafter((total_lo+n*tail_lo)*(1-8*U), -np.inf))
    mass_hi = np.nextafter((total_hi+n*tail_hi)*(1+8*U), np.inf)
    a = w/mass
    # Bound ||a_exact-a_nominal||_1 including widening the residual and division.
    err = (gamma*(H+1) + n*(tail_hi-tail_lo) + mass_hi-mass_lo)*2 + 1e-13
    lo_w = np.full(v, tail_lo)
    hi_w = np.full(v, tail_hi)
    lo_w[ids] = np.nextafter(head_w, -np.inf)
    hi_w[ids] = np.nextafter(head_w, np.inf)
    logw_hi = np.full(v, np.nextafter(log_number(tail_hi), np.inf))
    logw_hi[ids] = head
    coeff = np.nextafter(np.nextafter(logw_hi-teacher, np.inf)+lz_hi, np.inf)
    summands = np.nextafter(np.maximum(lo_w*coeff, hi_w*coeff), np.inf)
    real_upper = np.nextafter(summands.sum()+gamma*np.abs(summands).sum()+1e-14, np.inf)
    F_up = float(np.nextafter(np.float32(real_upper), np.float32(np.inf)))
    tail = np.ones(v, dtype=bool)
    tail[ids] = False
    return dict(ids=ids, tail=tail, a=a, err=err, lo=lower, hi=upper, F_up=F_up,
                F_native=float(raw_floor), mass_lo=mass_lo, alpha_lo=n*tail_lo/mass_hi*(1-8*U))


def safe_log(x):
    """Lower bound for log of an array of binary64 inputs >= 1 on this panel."""
    mantissa, exponent = np.frexp(x)
    t = (mantissa-1)/(mantissa+1)
    t2 = t*t
    poly = np.full_like(t, 1/25)
    for j in range(23, 0, -2):
        poly = 1/j + t2*poly
    # |t| <= 1/3; discarded series <= 2*(1/3)^27 / (27*(1-1/9)).
    return (2*t*poly + exponent*0.6931471805599453
            - 2e-13*(1+np.abs(exponent)))


def ball_upper(d, a, err, radii):
    """A feasible dual multiplier for each upper bound on KL(a||p).

    A binned surrogate picks the multiplier. Re-evaluate the bound on every
    original coordinate using the logarithm enclosure. a=None is the uniform law.
    """
    least, largest = float(d.min()), float(d.max())
    span = largest-least
    if span == 0:
        return np.full(len(radii), largest)
    depth = (largest-d)/span
    bins = 192
    index = np.minimum(np.rint(depth*bins).astype(np.int32), bins)
    weights = np.bincount(index, weights=a, minlength=bins+1).astype(float)
    weights /= weights.sum()
    v = np.arange(bins+1)/bins
    result = []
    for rho in radii:
        if rho >= 35:
            result.append(largest)
            continue
        left, right = -30., 12.
        for _ in range(23):
            mid = (left+right)/2
            delta = np.exp(mid)
            ratio = 1 + v/delta
            actual = np.log(np.sum(weights/ratio)) + np.sum(weights*np.log(ratio))
            if actual > rho:
                left = mid
            else:
                right = mid
        delta = float(np.exp((left+right)/2))
        t = span*delta
        # The exact Jensen test point is largest+t for this represented positive t.
        # Directed arithmetic encloses log(1 + (largest-d_i)/t) from below.
        diff = np.nextafter(largest-d, -np.inf)
        x = np.maximum(1, np.nextafter(1+np.nextafter(diff/t, -np.inf), -np.inf))
        logs = safe_log(x)
        e = logs.mean() if a is None else (logs*a).sum()
        logmax = max(1., float(np.max(np.abs(logs)))) + 1e-8
        e_lower = e-(err+4*len(d)*U)*logmax-1e-13
        exponent = np.nextafter(e_lower-rho, -np.inf)
        exp_lower = np.nextafter(exp_number(exponent), -np.inf)
        factor = np.nextafter(exp_lower-1, -np.inf)
        val = np.nextafter(largest-np.nextafter(t*factor, -np.inf), np.inf)
        result.append(min(largest, val))
    return np.array(result)


def payload_upper(d, low, high):
    """Relax head order, retain every cell, a common tail cap and total mass."""
    widths = high-low
    order = np.argsort(-d)
    rem = 1-low.sum()
    cum = np.cumsum(widths[order])
    boundary = min(int(np.searchsorted(cum, rem)), len(d)-1)
    lam = d[order[boundary]]
    # Any multiplier is safe; the sort only locates a good one.
    term = np.maximum(low*(d-lam), high*(d-lam))
    return float(lam+term.sum()+8*len(d)*U*(1+abs(lam)+np.abs(term).sum())+1e-12)


def bounds_one_side(d, row, radii):
    ids, tail, a = row["ids"], row["tail"], row["a"]
    low = np.zeros_like(d)
    high = np.full_like(d, row["hi"][-1])
    low[ids], high[ids] = row["lo"], row["hi"]
    base = payload_upper(d, low, high)
    mean = (a*d).sum()
    allowance = (row["err"]+4*len(d)*U)*(1+np.abs(d).max())
    pinsker = mean+allowance+np.ptp(d)*np.sqrt(radii*.5)
    el = ball_upper(d, a, row["err"], radii)
    B = ball_upper(d[tail], None, 0., radii/row["alpha_lo"]*(1+1e-13))
    # For an unknown tail mass m, B bounds the conditional expectation on the tail.
    # Collapse the conditionally bounded tail to one coordinate.
    dl = np.r_[low[ids], 0.]
    dh = np.r_[high[ids], np.nextafter(tail.sum()*high[tail][0], np.inf)]
    joint = np.minimum([payload_upper(np.r_[d[ids], b], dl, dh) for b in B],
                       np.minimum(base, el))
    return dict(cells_cap=np.full(len(radii), base), pinsker=pinsker,
                floor_el=el, joint=joint)


def run(cache, out):
    manifest = json.loads((cache/"manifest.json").read_text(encoding="utf8"))
    names = [n for n in manifest["candidates"] if n.startswith("fixed-")]
    if (len(names) != 5 or set(manifest["outputs"]) != set(manifest["candidates"]) | {"teacher"}
            or manifest["rows"] != 192 or manifest["docs"] != 48
            or digest_file(cache/manifest["panel"]) != manifest["panel_sha256"]):
        raise ValueError("Incomplete or inconsistent ranking panel")
    src = {}
    log_z = {}
    for name in ["teacher", *names]:
        meta = manifest["outputs"][name]
        f = cache/meta["scores"]
        if digest_file(f) != meta["scores_sha256"]:
            raise ValueError(f"Wrong logit file for {name}")
        src[name] = np.load(f, mmap_mode="r", allow_pickle=False)
        log_z[name] = lse_bounds(src[name])
    z = src["teacher"]
    lp = z-_logsumexp(z)
    t_lo, t_hi = log_z["teacher"]
    eta = max(float(np.abs(lp[i].astype(float)-(z[i].astype(float)-edge[i])).max())
              for edge in (t_lo,t_hi) for i in range(len(z)))+1e-12
    if eta > ETA:
        raise ArithmeticError("writer failed its declared log-probability envelope")
    pairs = list(combinations(names, 2))
    modes = ["upward_writer", "calibrated_legacy"]
    out.mkdir(parents=True, exist_ok=True)
    allrows, stats = [], []
    for k in KS:
        ids, head = encode_teacher(z, k)
        floors = np.concatenate([cached_kld_rows(ids[i:i+8], head[i:i+8], z[i:i+8], z.shape[1])
                                 for i in range(0,len(z),8)])
        rows = [make_row(z[i].astype(float), ids[i], head[i], t_hi[i], floors[i]) for i in range(len(z))]
        delta = max(0., max(r["F_up"]-r["F_native"] for r in rows))+1e-7
        np.asarray([r["F_up"] for r in rows], dtype="<f4").tofile(out/f"upward-floor-k{k}.f32")
        stats.append(dict(k=k, calibrated_addition=delta, max_weight_l1_error=max(r["err"] for r in rows)))
        bucket = {}
        for i,r in enumerate(rows):
            mass_lo = r["mass_lo"]
            F = np.maximum(0., [r["F_up"], r["F_native"]+delta])
            radii = np.maximum(0., F/mass_lo-log_number(mass_lo))+1e-12
            prob = np.exp(z[i].astype(float)-(t_lo[i]+t_hi[i])*.5)
            prob /= prob.sum()
            for A,B in pairs:
                d = src[B][i].astype(float)-src[A][i].astype(float)
                add_lo = log_z[A][0][i]-log_z[B][1][i]-1e-11
                add_hi = log_z[A][1][i]-log_z[B][0][i]+1e-11
                truth = (prob*d).sum()+(add_lo+add_hi)*.5
                upper = bounds_one_side(d, r, radii)
                negative = bounds_one_side(-d, r, radii)
                for method in upper:
                    for j,mode in enumerate(modes):
                        lo = add_lo-negative[method][j]-1e-10
                        hi = add_hi+upper[method][j]+1e-10
                        if not lo <= truth <= hi:
                            raise ArithmeticError((k,i,A,B,method,mode,lo,truth,hi))
                        bucket.setdefault((A,B,method,mode), []).append((lo,truth,hi))
            if (i+1)%48 == 0:
                print(f"K={k}: verified {i+1}/{len(rows)} rows",flush=True)
        for (A,B,method,mode), sample in bucket.items():
            ar = np.array(sample)
            lo,truth,hi = ar.mean(axis=0)
            lo,hi = lo-1e-11,hi+1e-11
            allrows.append(dict(k=k, candidate_A=A, candidate_B=B, method=method, floor_source=mode,
                                lower=lo, full_gap=truth, upper=hi, width=hi-lo, decided=int(hi<0 or lo>0),
                                row_decisions=int(np.count_nonzero((ar[:,0]>0)|(ar[:,2]<0))),
                                min_row_slack=float(np.minimum(ar[:,1]-ar[:,0],ar[:,2]-ar[:,1]).min())))
        with (out/"pairs.csv").open("w",newline="",encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=allrows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(allrows)
    meta = dict(panel_sha256=manifest["panel_sha256"], manifest_sha256=digest_file(cache/"manifest.json"),
                rows=len(z), pairs=len(pairs), logprob_error_limit=ETA, measured_logprob_error_upper=eta,
                k_diagnostics=stats, numpy=np.__version__, script_sha256=digest_file(Path(__file__)))
    (out/"audit.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT/"build/native-ranking")
    parser.add_argument("--out", type=Path, default=ROOT/"results/rank-floor")
    args = parser.parse_args()
    run(args.cache,args.out)
