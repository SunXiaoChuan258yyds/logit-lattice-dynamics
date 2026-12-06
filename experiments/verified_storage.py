"""CPU-only enclosures for the WikiText 0.01-nat storage choices."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import sys
from collections import Counter
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("distilgpt2", "opt-125m", "pythia-1b")
FORMATS = ("u4_64", "e4m3fn", "i8", "bf16", "f32")
DEC = Decimal.from_float
BUDGET = Decimal(".01")
GUARDED = BUDGET - Decimal("1e-10")
NEG, POS = -math.inf, math.inf


def digest(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            result.update(chunk)
        return result.hexdigest()


def exp_table():
    with localcontext() as ctx:
        ctx.prec = 80
        table = []
        for k in range(-256, 257):
            reference = (Decimal(k)/4).exp()
            entry = float(reference)
            tolerance = DEC(entry)*Decimal(2)**-51
            if not (DEC(entry)-tolerance < reference.next_minus() and
                    reference.next_plus() < DEC(entry)+tolerance):
                raise ArithmeticError("Invalid binary64 exponential table entry")
            table.append(entry)
        return np.array(table)


TABLE = exp_table()


def exp_hat(x):
    """Relative error below 2**-46; see the derivation in the result README."""
    if np.min(x) < -64 or np.max(x) > 64:
        raise ArithmeticError("Input outside certified exponent range")
    k = np.floor(4*x).astype(np.int32)
    residual = x - k*.25
    poly = np.ones_like(residual, dtype=np.float64)
    for j in range(14, 0, -1):
        poly = 1 + residual*poly/j
    return TABLE[k+256]*poly


def pair_sum(values):
    """Each input traverses at most ceil(log2(n)) additions."""
    level = values
    while len(level) > 1:
        even = len(level) - len(level) % 2
        pairs = level[:even:2] + level[1:even:2]
        level = pairs if even == len(level) else np.append(pairs, level[-1])
    return float(level[0])


def average(p, values):
    return pair_sum(p * values)


def outward(mid, radius):
    return (math.nextafter(mid-radius, NEG), math.nextafter(mid+radius, POS))


def plus_exact(a, b):
    """Knuth TwoSum checks exact dyadic additions used in the format metadata."""
    total = a+b
    bprime = total-a
    residual = (a-(total-bprime))+(b-bprime)
    if np.any(residual != 0):
        raise ArithmeticError("Inexact dyadic grid operation")
    return total


def center_data(z):
    shifted = plus_exact(z, -z.max())
    w = exp_hat(shifted)
    p = w / pair_sum(w)
    # The midpoint of a binade boundary is computed in binary64.
    avg = average(p, z)
    lo, hi = outward(avg, math.ldexp(float(np.abs(z).max()), -42))
    center = np.float32(avg)
    below = np.nextafter(center, np.float32(-np.inf))
    above = np.nextafter(center, np.float32(np.inf))
    if not (float(below)*.5+float(center)*.5 < lo and hi < float(above)*.5+float(center)*.5):
        raise ArithmeticError("Exact softmax mean may round to two FP32 values")
    # Independent chain above certifies the real mean. Separately verify the
    # precise FP32 center used by the archived NumPy encoder on these inputs.
    archive_weights = np.exp(shifted)
    archive_center = np.float32(np.sum((archive_weights/archive_weights.sum())*z))
    if archive_center != center:
        raise ArithmeticError("Archived centering arithmetic changes the grid")
    centered = plus_exact(z, -float(center))
    y = centered.astype(np.float32).astype(np.float64)
    minus_error = np.abs(plus_exact(y, -centered))
    return p, y, minus_error, float(center)


def ceil_ratio_f32(numerator, den):
    f = np.asarray(numerator/den, dtype=np.float32)
    f = np.where(f.astype(float)*den < numerator, np.nextafter(f, np.float32(np.inf)), f)
    prev = np.nextafter(f, np.float32(-np.inf))
    if not (np.all(f.astype(float)*den >= numerator) and np.all(prev.astype(float)*den < numerator)):
        raise ArithmeticError("Incorrect upward FP32 metadata")
    return f.astype(float)


def grid_radius(name, y):
    n = len(y)
    if name == "u4_64":
        blocks = np.pad(y, (0, (-n)%64), mode="edge").reshape(-1, 64)
        low = blocks.min(axis=1)
        scale = ceil_ratio_f32(plus_exact(blocks.max(axis=1), -low), 15)
        return np.where(blocks == low[:, None], 0., .5*scale[:, None]).ravel()[:n]
    if name == "i8":
        return np.where(y == 0, 0., ceil_ratio_f32(np.abs(y).max(), 127)*.5)
    scale_exp = 0
    if name == "e4m3fn":
        mx = np.abs(y).max()
        if mx:
            scale_exp = math.frexp(mx)[1]-9
            if math.ldexp(448., scale_exp) < mx:
                scale_exp += 1
            if not math.ldexp(448., scale_exp-1) < mx <= math.ldexp(448., scale_exp):
                raise ArithmeticError("Invalid E4M3 power-of-two scale")
        mantissa_bits, min_exp = 3, -9
    else:
        mantissa_bits, min_exp = 7, -133
    scaled = np.ldexp(y, -scale_exp)
    _, power = np.frexp(np.abs(scaled))
    half = np.ldexp(np.ones_like(y), np.maximum(power-2-mantissa_bits, min_exp-1)+scale_exp)
    return np.where(y == 0, 0., half)


def scalar_ln_lower(value):
    with localcontext() as ctx:
        ctx.prec = 70
        small = DEC(value).ln().next_minus()
        result = math.nextafter(float(small), NEG)
        if DEC(result) > small:
            raise ArithmeticError("Invalid outward log conversion")
        return result


def range_interval(t):
    largest = np.partition(t, -2)[-2:]
    with localcontext() as ctx:
        ctx.prec = 70
        # d is enclosed separately, then monotonicity of the range bound is used.
        d = DEC(float(largest[0])) + DEC(float(largest[1]))
        if d == 0:
            return 0., 0.
        def evaluate(x, inverse):
            # Each endpoint uses the unfavorable direction in both occurrences.
            exp = x.exp()
            lo = (exp.next_minus()-1).next_minus()
            hi = (exp.next_plus()-1).next_plus()
            if inverse:
                lg = (hi/x).next_plus().ln().next_plus()
                tail = (x/lo).next_plus()
                return ((lg-1).next_plus()+tail).next_plus()
            lg = (lo/x).next_minus().ln().next_minus()
            tail = (x/hi).next_minus()
            return ((lg-1).next_minus()+tail).next_minus()
        low, high = evaluate(d.next_minus(), False), evaluate(d.next_plus(), True)
        left, right = math.nextafter(float(low), NEG), math.nextafter(float(high), POS)
        if DEC(left) > low or DEC(right) < high:
            raise ArithmeticError("Invalid outward range conversion")
        return left, right


def bounds(p, t):
    """Any proposed shift/vertex/relaxed point gives the one-sided proofs."""
    ep = exp_hat(t)
    em = 1 / ep
    # Proposal only. No correctness claim depends on libm, sort stability,
    # cumulative-sum roundoff, or optimality of the proposed witnesses.
    order = np.argsort(-t, kind="stable")
    step = p[order] * (ep[order]-em[order])
    start = average(p, em)
    ends = start + np.cumsum(step)
    direction = np.ones_like(t)
    positive = t[order] > 0
    direction[positive] = np.sinh(t[order][positive]) / t[order][positive]
    hits = np.flatnonzero(ends >= direction)
    index = int(hits[0]) if len(hits) else len(t)
    high = np.zeros(len(t), dtype=bool)
    high[order[:index]] = True
    v = np.where(high, ep, em)
    signed = np.where(high, t, -t)
    z0, m0 = average(p, v), average(p, signed)
    j = int(order[index]) if index < len(t) else 0
    dz = p[j]*(ep[j]-em[j]) if index < len(t) else 0.
    dm = 2*p[j]*t[j] if index < len(t) else 0.
    fraction = float(np.clip((direction[index]-z0)/dz, 0., 1.)) if dz > 0 else 0.
    b = -math.log(z0+fraction*dz)
    eb = float(exp_hat(np.asarray(b)))
    max_t, max_ep = float(t.max()), float(ep.max())
    # 2^-38 exceeds the weighting, elementary approximation, and expression
    # errors together, including the three final scalar operations.
    tol_z = math.ldexp(1+max_ep, -38)
    tol_m = math.ldexp(1+max_t, -38)

    def lower(x):
        zlo = outward(z0+x*dz, tol_z)[0]
        mhi = outward(m0+x*dm, tol_m)[1]
        return math.nextafter(scalar_ln_lower(zlo) - mhi, NEG)

    vertex0, vertex1 = lower(0.), lower(1.)
    vertex = max(vertex0, vertex1)
    relax = max(vertex, lower(fraction))
    raw_tangent = average(p, ep-1-t)
    tangent = outward(raw_tangent, math.ldexp(1+max_ep+max_t, -38))
    h = np.maximum(eb*ep-1-b-t, eb*em-1-b+t)
    scan = outward(average(p, h), math.ldexp(1+eb*max_ep+abs(b)+max_t, -38))[1]
    return (vertex, relax, min(scan, tangent[1]), *tangent, *range_interval(t),
            b, index, fraction, int(vertex1 > vertex0))


def nbytes(name, n):
    return {"u4_64": 1+8*((n+63)//64)+(n+1)//2, "e4m3fn": 3+n,
            "i8": 5+n, "bf16": 1+2*n, "f32": 1+4*n}[name]


def load_decisions(path):
    by_id = {}
    with gzip.open(path, "rt", encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["article_id"], int(row["position"])
            formats = by_id.setdefault(key, {})
            if row["format"] in formats:
                raise ValueError("Duplicate archived row")
            formats[row["format"]] = row
    return by_id


FIELDS = ("article_id", "position", "format", "nbytes", "center", "vertex_lower", "relax_lower",
          "scan_upper", "tangent_lower", "tangent_upper", "range_lower", "range_upper",
          "tangent_shift", "prefix_count", "split_fraction", "vertex_adds_split")


def run_model(model, cache, out):
    storage = ROOT / "results/storage"
    manifest = json.loads((storage / f"{model}-run.json").read_text(encoding="utf8"))
    reference = storage / f"{model}-rows.csv.gz"
    metadata = json.loads((storage / f"{model}-storage.json").read_text(encoding="utf8"))
    if digest(reference) != metadata["rows_sha256"]:
        raise ValueError("Archived row hash mismatch")
    previous = load_decisions(reference)
    cachefile = cache / f"storage-{model}.npz"
    counts = Counter()
    closest = {p: None for p in ("scan", "tangent", "range", "selected", "minimum")}
    zero = (0.,)*11
    dest = out / f"{model}-bounds.csv.gz"
    tmp = dest.with_suffix(".part")
    with np.load(cachefile, allow_pickle=False) as data, tmp.open("wb") as raw, \
         gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz, \
         io.TextIOWrapper(gz, encoding="utf8", newline="") as stream:
        scores = data["scores"]
        docs = [str(x) for x in data["article_id"]]
        positions = list(map(int, data["position"]))
        if (scores.dtype != np.dtype("<f4") or not scores.flags.c_contiguous or
            scores.shape != (len(docs), len(positions), manifest["vocabulary"]) or
            not 2 <= scores.shape[2] <= 65536 or
            hashlib.sha256(memoryview(scores).cast("B")).hexdigest() != manifest["clean_scores_sha256"] or
            hashlib.sha256("\n".join(docs).encode()).hexdigest() != manifest["article_ids_sha256"] or
            len(set(docs)) != len(docs) or positions != manifest["positions"] or
            set(previous) != {(doc, pos) for doc in docs for pos in positions}):
            raise ValueError("Cache does not match input manifest")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for i, doc in enumerate(docs):
            for k, pos in enumerate(positions):
                z = scores[i, k].astype(float)
                p, y, extra, center = center_data(z)
                boxes = {name: bounds(p, plus_exact(grid_radius(name, y), extra)) for name in FORMATS[:-1]}
                boxes["f32"] = zero
                obs = previous[doc, pos]
                costs = {name:nbytes(name, len(z)) for name in FORMATS}
                if set(obs) != set(FORMATS) or any(int(obs[f]["nbytes"]) != costs[f] for f in FORMATS):
                    raise ValueError("Candidate menu or bit costs differ")
                for f, val in boxes.items():
                    writer.writerow((doc, pos, f, costs[f], center, *val))
                costsorted = sorted(FORMATS, key=costs.get)
                def update(key, gap, name):
                    before = closest[key]
                    if before is None or gap < before["margin"]:
                        closest[key] = dict(margin=gap, article_id=doc, position=pos, format=name)

                for policy, endpoints in (("scan",(1,2)), ("tangent",(3,4)), ("range",(5,6))):
                    eligible = [f for f in costsorted if
                                float(obs[f][policy])+(1e-10 if float(obs[f][policy]) else 0) <= .01]
                    chosen = eligible[0]
                    passed = DEC(boxes[chosen][endpoints[1]]) <= GUARDED
                    cheaper = [f for f in costsorted if costs[f] < costs[chosen]]
                    rejected = all(DEC(boxes[f][endpoints[0]]) > GUARDED for f in cheaper)
                    counts[policy+"_decision_verified"] += int(passed and rejected)
                    counts[policy+"_selected_"+chosen] += 1
                    margin, contender = min(
                        [(float(GUARDED-DEC(boxes[chosen][endpoints[1]])), chosen)] +
                        [(float(DEC(boxes[f][endpoints[0]])-GUARDED), f) for f in cheaper])
                    update(policy, margin, contender)
                    if policy == "scan":
                        counts["chosen_risk_verified"] += int(DEC(boxes[chosen][2]) <= BUDGET)
                        counts["chosen_risk_verified_by_zero_tangent"] += int(DEC(boxes[chosen][4]) <= BUDGET)
                        update("selected", float(BUDGET-DEC(boxes[chosen][2])), chosen)
                        robust = all(DEC(boxes[f][0]) > BUDGET for f in cheaper)
                        counts["chosen_box_minimum_verified"] += int(passed and robust)
                        prior = all(float(obs[f]["lower"])-1e-10 > .01 for f in cheaper)
                        counts["prior_minimum_recovered"] += int(prior and passed and robust)
                        counts["prior_minimum_count"] += int(prior)
                        if passed and robust and cheaper:
                            margin, contender = min((float(DEC(boxes[f][0])-BUDGET), f) for f in cheaper)
                            update("minimum", margin, contender)
                counts["rows"] += 1
        if counts["rows"] != len(previous):
            raise ValueError("Incomplete verification")
    tmp.replace(dest)
    summary = dict(model=model, counts=dict(sorted(counts.items())), closest=closest,
                   verified_rows_sha256=digest(dest), clean_scores_sha256=manifest["clean_scores_sha256"],
                   archive_rows_sha256=digest(reference))
    (out / f"{model}.json").write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n", encoding="utf8")
    print(model, dict(counts), flush=True)


def score_records(models, out):
    """Portable audit from archived bounds and scalar observations, without logits."""
    totals, undetermined = {}, []
    for model in models:
        path = out/f"{model}-bounds.csv.gz"
        info = json.loads((out/f"{model}.json").read_text(encoding="utf8"))
        observation_path = ROOT/f"results/storage/{model}-rows.csv.gz"
        if digest(path) != info["verified_rows_sha256"] or digest(observation_path) != info["archive_rows_sha256"]:
            raise ValueError("Archive mismatch in portable audit")
        recorded = load_decisions(observation_path)
        certificates = load_decisions(path)
        if set(recorded) != set(certificates):
            raise ValueError("Mismatched input keys")
        tally = Counter()
        for (article, pos), records in certificates.items():
            old = recorded[article, pos]
            ranked = sorted(FORMATS, key=lambda f:int(records[f]["nbytes"]))
            if (set(records) != set(old) or set(old) != set(FORMATS) or
                    any(int(old[f]["nbytes"]) != int(records[f]["nbytes"]) for f in FORMATS)):
                raise ValueError("Format or cost mismatch")
            def bound(fmt, direction):
                return DEC(float(records[fmt][direction]))
            for name, low, high in (("scan", "relax_lower", "scan_upper"),
                                    ("tangent", "tangent_lower", "tangent_upper"),
                                    ("range", "range_lower", "range_upper")):
                select = next(f for f in ranked if float(old[f][name]) + (1e-10 if float(old[f][name]) else 0) <= .01)
                cheaper = [f for f in ranked if int(records[f]["nbytes"]) < int(records[select]["nbytes"])]
                tally[name+"_decision_verified"] += int(bound(select, high) <= GUARDED and
                                                        all(bound(f, low)>GUARDED for f in cheaper))
                if name == "scan":
                    tally["chosen_risk_verified"] += int(bound(select, high) <= BUDGET)
                    unresolved = [f for f in cheaper if bound(f,"vertex_lower") <= BUDGET]
                    tally["chosen_box_minimum_verified"] += int(not unresolved and bound(select, high)<=BUDGET)
                    for f in unresolved:
                        undetermined.append((model, article, pos, select, f, records[f]["vertex_lower"],
                                             records[f]["scan_upper"]))
        for name, count in tally.items():
            if info["counts"][name] != count:
                raise ValueError(f"Summary mismatch: {model}, {name}")
        totals[model] = dict(rows=len(recorded), **tally)
    with (out/"unresolved.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("model","article_id","position","chosen","cheaper_candidate",
                         "candidate_vertex_lower","candidate_scan_upper"))
        writer.writerows(undetermined)
    report = dict(budget_nat="0.01", guarded_policy_cutoff="0.0099999999", models=totals,
                  undecided_rows=len({tuple(r[:3]) for r in undetermined}),
                  unresolved_sha256=digest(out/"unresolved.csv"))
    (out/"summary.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n", encoding="utf8")
    print(json.dumps(report, sort_keys=True), flush=True)



def scalar_spots(model, cache, out):
    """Recalculate nearest decision comparisons directly in 70-digit decimal."""
    info = json.loads((out / f"{model}.json").read_text(encoding="utf8"))
    required = {}
    for mode, case in info["closest"].items():
        key = case["article_id"], int(case["position"]), case["format"]
        required.setdefault(key, []).append(mode)
    path = out / f"{model}-bounds.csv.gz"
    if digest(path) != info["verified_rows_sha256"]:
        raise ValueError("Signed-witness archive changed")
    with gzip.open(path, "rt", encoding="utf8", newline="") as file:
        records = {(row["article_id"], int(row["position"]), row["format"]): row
                   for row in csv.DictReader(file)}
    reports = []
    with np.load(cache / f"storage-{model}.npz", allow_pickle=False) as data, localcontext() as ctx:
        ctx.prec = 70
        docs, positions = data["article_id"].tolist(), data["position"].tolist()
        scores = data["scores"]
        if hashlib.sha256(memoryview(scores).cast("B")).hexdigest() != info["clean_scores_sha256"]:
            raise ValueError("Spot-check input hash differs")
        for key, roles in required.items():
            doc, pos, fmt = key
            row = records[key]
            z = scores[docs.index(doc), positions.index(pos)].astype(float)
            raw = [DEC(float(a)) for a in z]
            shift = max(raw)
            weights = [(a-shift).exp() for a in raw]
            total = sum(weights)
            center = float(np.float32(float(sum(w*a for w,a in zip(weights,raw))/total)))
            if center != float(row["center"]):
                raise ValueError("70-digit center differs")
            y = (z-center).astype(np.float32).astype(float)
            t = grid_radius(fmt, y) + np.abs(y-(z-center))
            order = sorted(range(len(t)), key=lambda i: -t[i])
            b = DEC(float(row["tangent_shift"]))
            exp_b = b.exp()
            q = int(row["prefix_count"])
            fraction = DEC(float(row["split_fraction"]))
            add = int(row["vertex_adds_split"])
            zsum, meansum, hsum, hzero = [Decimal(0)]*4
            dz = dm = Decimal(0)
            cache_exp = {}
            for rank, index in enumerate(order):
                u = float(t[index])
                if u not in cache_exp:
                    a = DEC(u)
                    ep = a.exp()
                    cache_exp[u] = a, ep, (-a).exp()
                a, ep, em = cache_exp[u]
                w = weights[index]
                sign = 1 if rank < q else -1
                zsum += w*(ep if sign > 0 else em)
                meansum += w*sign*a
                hzero += w*(ep-1-a)
                hsum += w*max(exp_b*ep-1-b-a, exp_b*em-1-b+a)
                if rank == q:
                    dz, dm = w*(ep-em), w*2*a
            def value(f):
                return ((zsum+f*dz)/total).ln()-(meansum+f*dm)/total
            vertex = value(add)
            relaxed = max(value(fraction), vertex)
            tangent = hzero/total
            scan = min(tangent, hsum/total)
            span = sum(DEC(float(t[i])) for i in order[:2])
            width = span.exp()-1
            specht = (width/span).ln()-1+span/width
            vals = (("vertex_lower", vertex, "lower"), ("relax_lower", relaxed, "lower"),
                    ("scan_upper", scan, "upper"), ("tangent_lower", tangent, "lower"),
                    ("tangent_upper", tangent, "upper"), ("range_lower", specht, "lower"),
                    ("range_upper", specht, "upper"))
            # The CSV floats are round-trip encodings, so interpret their exact binary values.
            for field, reference, kind in vals:
                stored = DEC(float(row[field]))
                if not (stored <= reference if kind == "lower" else stored >= reference):
                    raise ArithmeticError(f"70-digit discrepancy in {model} {roles} {field}")
            reports.append(dict(article_id=doc, position=pos, format=fmt, closest_to=roles,
                                vertex_70d=str(vertex), fractional_or_vertex_70d=str(relaxed),
                                best_tangent_70d=str(scan), zero_tangent_70d=str(tangent),
                                specht_70d=str(specht)))
    (out / f"{model}-spots.json").write_text(json.dumps(reports, indent=2)+"\n", encoding="utf8")
    print(f"{model}: {len(reports)} direct decimal recalculations", flush=True)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT/"build/strong-cache")
    parser.add_argument("--out", type=Path, default=ROOT/"results/storage-interval")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--spots", action="store_true", help="Recheck the nearest stored witnesses with Decimal")
    parser.add_argument("--records", action="store_true", help="Check public records and list indeterminate rows")
    args = parser.parse_args()
    if (sys.float_info.radix != 2 or sys.float_info.mant_dig != 53 or
        sys.float_info.rounds != 1 or np.finfo(np.float32).nmant != 23):
        raise RuntimeError("Requires IEEE binary64 and binary32, round to nearest")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.records:
        score_records(args.models, args.out)
        sys.exit(0)
    for model_name in args.models:
        if args.spots:
            scalar_spots(model_name, args.cache, args.out)
        else:
            run_model(model_name, args.cache, args.out)

