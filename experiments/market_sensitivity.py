"""Frozen local-BF16 sensitivity and attainable certificates for physical market packets."""
import argparse
import csv
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from market_capture import DEFAULT, SOURCE, panel
from market_score import RECORD, SCALE, U, certificate_packet, certified_softmax, pair_bounds
from paired_reference import normalized
from rank_native_gguf import digest_file
from verified_storage import pair_sum


DEN = 1 << 51
GRID = 1 << 40
GAMMA_DEN = 10_000


def inner_masses(packet, vocab):
    """Exact integer head masses and tail allocation, or a mathematical infeasibility reason."""
    ids = packet["id"].astype(np.int64)
    ticks = packet["ticks"].astype(np.int64)
    k = len(ids)
    if (not 0 < k <= 512 or k >= vocab or len(set(ids)) != k or
            min(ids) < 0 or max(ids) >= vocab or np.any(ticks < 0) or
            np.any(ticks[:-1] < ticks[1:]) or sum(map(int, ticks)) > SCALE):
        raise ValueError("Invalid packet IDs or probability bins")
    head = 2048 * ticks + 1536 - 2 * np.arange(k, dtype=np.int64)
    if np.any(head // 2048 != ticks) or np.any(head[:-1] <= head[1:]):
        raise ArithmeticError("Head does not encode its original ordered bins")
    tail = np.ones(vocab, dtype=bool)
    tail[ids] = False
    n = vocab - k
    cap = int(head[-1]) - 1
    remaining = DEN - sum(map(int, head)) - n
    if cap < 1 or not 0 <= remaining <= n * (cap - 1):
        return None, f"tail cannot absorb residual: extra={remaining}, capacity={n*(cap-1)}"
    full, last = divmod(remaining, cap-1) if cap > 1 else (0, 0)
    if sum(map(int, head)) + n + full*(cap-1) + last != DEN:
        raise ArithmeticError("Integer mass fails to sum to one")
    return (ids, head, tail, cap-1, full, last), None


def difference(a,b):
    """Exact FP32 contrast in two binary64 components (error-free TwoSum)."""
    d=b-a
    y=d-b
    tail=(b-(d-y))+(-a-y)
    return d, tail if np.any(tail) else None


def coefficient_order(d,remainder):
    return np.argsort(d,kind="stable") if remainder is None else np.lexsort((remainder,d))


def witness_values(scheme, d, remainder=None):
    """Values for two feasible completions, at the greedy extrema of the supplied d."""
    ids, head, tail, extra_cap, full, last = scheme
    values = d[tail]
    values = values[coefficient_order(values,None if remainder is None else remainder[tail])]
    base = pair_sum((head.astype(float)/DEN) * d[ids]) + pair_sum(values) / DEN
    def fill(v):
        value = base
        if full:
            value += pair_sum(v[:full] * (extra_cap / DEN))
        if last:
            value += v[full] * (last / DEN)
        return value
    return fill(values), fill(values[::-1])


def down(x):
    return math.nextafter(float(x), -math.inf)


def up(x):
    return math.nextafter(float(x), math.inf)


def error_budgets(a,b,za,zb,prel):
    mag = float(1 + np.max(np.abs(a)) + np.max(np.abs(b)) + max(map(abs, za)) + max(map(abs, zb)))
    arithmetic = (48 + 4*math.ceil(math.log2(len(a)))) * U * mag
    dense = arithmetic + (2*prel + len(a)*math.exp(-510.)) * mag
    return down(za[0]-zb[1]), up(za[1]-zb[0]), arithmetic, dense


def shifted_enclosure(value,budget):
    shift_lo,shift_hi,_,error=budget
    return down(down(value+shift_lo)-error), up(up(value+shift_hi)+error)


def permutable(z,p,packet):
    """Preserve all logits at or above the packet boundary, including omitted ties."""
    tail = np.flatnonzero(z < z[int(packet["id"][-1])])
    source_order = tail[np.argsort(z[tail],kind="stable")]
    frozen = np.flatnonzero(z >= z[int(packet["id"][-1])])
    return frozen,tail,source_order,p[source_order]


def permutation_extrema(scheme,p,d,budget,remainder=None):
    frozen,tail,_,weights = scheme
    fixed_value = pair_sum(p[frozen]*d[frozen])
    if len(tail):
        values=d[tail]
        ordered=values[coefficient_order(values,None if remainder is None else remainder[tail])]
        bottom = fixed_value+pair_sum(weights*ordered[::-1])
        top = fixed_value+pair_sum(weights*ordered)
    else:
        bottom=top=fixed_value
    return shifted_enclosure(bottom,budget)[1], shifted_enclosure(top,budget)[0]


def rearranged_teacher(z,scheme,d,remainder=None):
    """Move the ascending source logits to ascending contrast coordinates; preserve padding."""
    _,tail,src,_ = scheme
    target = tail[coefficient_order(d[tail],None if remainder is None else remainder[tail])]
    alt=z.copy()
    alt[target]=z[src]
    return alt


def contrast(packet, scheme, a, b, za, zb, p, prel, coefficients=None):
    """Outer min/max, two attained-value one-sided bounds, and replay enclosure."""
    if np.array_equal(a, b):
        return (0.,) * 6
    d,remainder = difference(a,b) if coefficients is None else coefficients
    outer_lo, outer_hi = pair_bounds(packet, a, b, za, zb)
    # All inner weights are exact dyadics; each weighted sum has at most
    # ceil(log2(V)) levels. This also covers b-a and the partition shifts.
    # certified_softmax drops shifted values below -512. Their total mass is
    # <= V exp(-512), since the shifted partition is at least one.
    budget=error_budgets(a,b,za,zb,prel)
    shift_lo, shift_hi, arithmetic, _ = budget
    center = pair_sum(p * d)
    real_lo,real_hi=shifted_enclosure(center,budget)
    # For the realized packet, the original teacher is a feasible completion.
    # It also supplies one witness when the specific inner family is empty.
    min_upper, max_lower = real_hi, real_lo
    if scheme is not None:
        left, right = witness_values(scheme, d, remainder)
        min_upper = min(min_upper, up(up(left + shift_hi) + arithmetic))
        max_lower = max(max_lower, down(down(right + shift_lo) - arithmetic))
    if outer_lo > min_upper or max_lower > outer_hi or real_lo > real_hi:
        raise ArithmeticError("Inconsistent witness, packet or replay bounds")
    return outer_lo, outer_hi, min_upper, max_lower, real_lo, real_hi


def integer_bound(x, ceiling):
    """Floor or ceil GRID*x using the exact binary64 integer ratio."""
    n, d = float(x).as_integer_ratio()
    return -((-n*GRID)//d) if ceiling else (n*GRID)//d


def halves(actual, hidden):
    total = np.zeros((1, actual.shape[1]), dtype=np.int64)
    count = np.zeros(1, dtype=np.int16)
    for opened, unread in zip(actual, hidden):
        total = np.concatenate([total + unread, total + opened])
        count = np.concatenate([count, count + 1])
    return total, count


def minimum(actual, hidden, threshold, names, cases):
    """Check every subset and candidate; inputs are exact integer scores on a common grid."""
    n, m, _ = actual.shape
    # This bound also covers partial sums in splitting into two half tables.
    largest = max(abs(int(x)) for arr in (actual, hidden) for x in arr.flat)
    if n * largest >= 2**63:
        raise OverflowError("Exact subset sums exceed int64")
    split = n//2
    opt = None
    by_candidate = {}
    for i in range(m):
        left, lc = halves(actual[:split, i], hidden[:split, i])
        right, rc = halves(actual[split:, i], hidden[split:, i])
        best = None
        for start in range(0, len(left), 32):
            t = left[start:start+32, None, :] + right[None, :, :]
            ok = np.all(t <= threshold, axis=2)
            if not np.any(ok):
                continue
            costs = lc[start:start+32, None] + rc[None, :]
            least = int(costs[ok].min())
            local, other = np.argwhere(ok & (costs == least))[0]
            mask = int(start+local) | (int(other) << split)
            if best is None or (least, mask) < best:
                best = least, mask
        if best is not None:
            by_candidate[names[i]] = dict(reads=best[0], cases=[c for j,c in enumerate(cases) if best[1] & (1<<j)])
            if opt is None or (best[0], names[i]) < opt:
                opt = best[0], names[i]
        else:
            by_candidate[names[i]] = None
    return dict(reads=opt[0] if opt else None, candidate=opt[1] if opt else None, by_candidate=by_candidate)


def aggregate(values, orientation):
    """Sum the eight rows per case exactly after conservative rowwise dyadic rounding."""
    n, k, m, _ = values.shape
    result = np.zeros((n, m, m), dtype=np.int64)
    for i,j,h in np.ndindex(n,m,m):
        q = sum(integer_bound(x, orientation) for x in values[i,:,j,h])
        if abs(q) >= 2**63:
            raise OverflowError("Exact case sum exceeds int64")
        result[i,j,h] = q
    return result


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def checked_replay_table(path, n_rows):
    table = {}
    with path.open(newline="", encoding="utf-8") as inp:
        for row in csv.DictReader(inp):
            case, s, pos = row["case"], int(row["stratum"]), int(row["position"])
            a, b = row["a"], row["b"]
            lo, hi = float(row["lower"]), float(row["upper"])
            if not math.isfinite(lo) or not math.isfinite(hi) or lo>hi or a==b or (case,s,pos,a,b) in table:
                raise ValueError("Invalid previously verified replay enclosure")
            table[case,s,pos,a,b], table[case,s,pos,b,a] = (lo,hi),(-hi,-lo)
    if len(table) != 2*n_rows:
        raise ValueError("Wrong number of replay enclosures")
    return table


def input_files(root, names, cases):
    inputs = {}
    receipt_hashes = {}
    shared_backend = set()
    docs = [dict(case=name, positions=pos, n_tokens=len(ids)) for name,ids,pos in cases]
    for name in names:
        path = root/(name+".npy")
        receipt = json.loads((root/(name+"-run.json")).read_bytes())
        sha = digest_file(path)
        if (receipt["candidate"] != name or receipt["sha256"] != sha or receipt["documents"] != docs or
                receipt["gguf"] != SOURCE["models"][name] or receipt["backend"] != "cpu" or receipt["threads"] != 4):
            raise ValueError(f"Capture receipt mismatch for {name}")
        shared_backend.add((receipt["runtime_sha256"], receipt["context"], receipt["threads"]))
        inputs[name] = np.load(path, mmap_mode="r", allow_pickle=False)
        if inputs[name].dtype.str != "<f4" or inputs[name].shape != (8*len(cases), SOURCE["width"]):
            raise ValueError(f"Unexpected capture format for {name}")
        receipt_hashes[name] = sha
    if len(shared_backend) != 1:
        raise ValueError("Local streams have different execution conditions")
    return inputs, receipt_hashes


def run(root, score_dir, out):
    cases = panel(root)
    names = sorted(set(SOURCE["models"])-{"control"})
    inputs, hashes = input_files(root, [*names, "control"], cases)
    selection = root/"selection.json"
    receipt = json.loads((root/"teacher-receipt.json").read_bytes())
    specs = {(x["case"],x["stratum"]): x for x in json.loads(selection.read_bytes())["rows"]}
    teachers = {(x["spec"]["case"],x["spec"]["stratum"]): x for x in receipt["receipts"]}
    if receipt["selection_sha256"] != digest_file(selection) or len(specs) != 168 or set(specs) != set(teachers):
        raise ValueError("Teacher receipts and frozen selection differ")
    raw_packet = score_dir/"head512.bin"
    packet_bytes = raw_packet.read_bytes()
    if len(packet_bytes) != len(specs)*512*RECORD.itemsize:
        raise ValueError("Wrong physical packet length")
    packets = np.frombuffer(packet_bytes, dtype=RECORD).reshape(len(specs), 512)
    with (score_dir/"scores.csv").open(newline="", encoding="utf-8") as f:
        primary = {(r["case"], int(r["position"]), r["candidate"]): float(r["dense"]) for r in csv.DictReader(f)}
    if len(primary) != len(specs)*len(names):
        raise ValueError("Missing primary dense scores")
    opened_path = score_dir/"opened-bounds.csv"
    observed = checked_replay_table(opened_path, len(specs)*math.comb(len(names),2))
    positions, pair_rows, invalid, witness_rows = [], [], [], []
    val = SOURCE["valid"]
    sums = np.zeros((2, len(specs), len(names)))
    rank = sorted(names,key=lambda candidate:(math.fsum(v for (_,_,c),v in primary.items() if c==candidate),candidate))
    champ,runner = names.index(rank[0]),names.index(rank[1])
    alt_kl=np.zeros((len(specs),len(names)))
    witness_gaps=[]
    # Upper sides only: ordered contrast i-j includes the sign-reversed counterpart.
    shape = (len(cases), 8, len(names), len(names))
    outer, inner, perm, true_hi, true_lo = (np.zeros(shape) for _ in range(5))
    for case_index, (name, _, points) in enumerate(cases):
        for s, pos in enumerate(points):
            r = 8*case_index+s
            spec, record = specs[name,s], teachers[name,s]
            path = root/spec["npy"]
            ext = np.load(path, allow_pickle=False)
            if (record["spec"] != spec or record["revision"] != SOURCE["revision"] or
                    spec["position"] != pos or ext.shape != (SOURCE["width"],) or ext.dtype.str != "<f4" or
                    digest_file(path) != record["npy_sha256"] or hashlib.sha256(ext.tobytes()).hexdigest() != record["range_sha256"]):
                raise ValueError(f"Teacher hash or row mismatch: {name}, {pos}")
            external_full=ext
            ext = external_full[:val]
            pkt = packets[r]
            if certificate_packet(ext, 512).tobytes() != pkt.tobytes():
                raise ValueError(f"Dense teacher did not produce the supplied physical packet: {name}, {pos}")
            scheme, reason = inner_masses(pkt, val)
            if reason:
                invalid.append(dict(case=name, stratum=s, position=pos, reason=reason))
            q = np.stack([inputs[candidate][r,:val] for candidate in names]).astype(float)
            local = inputs["control"][r,:val]
            if not np.isfinite(local).all():
                raise FloatingPointError("Nonfinite local control")
            partitions = [certified_softmax(logits)[2] for logits in q]
            p, prel, _ = certified_softmax(ext)
            rearrangement=permutable(ext,p,pkt)
            lq = normalized(q)
            for h, source in enumerate((ext, local)):
                lp = normalized(source)
                sums[h,r] = np.sum(np.exp(lp) * (lp-lq), axis=1)
            for j,candidate in enumerate(names):
                if abs(primary[name,pos,candidate]-sums[0,r,j]) > 1.e-10:
                    raise ArithmeticError("Cannot reproduce the primary full-vocabulary KL")
                positions.append((name, s, pos, candidate, *sums[:,r,j]))
            fixed_d,fixed_rest=difference(q[champ],q[runner])
            alt=rearranged_teacher(external_full,rearrangement,fixed_d,fixed_rest)
            alt_bytes=certificate_packet(alt[:val],512).tobytes()
            if alt_bytes!=pkt.tobytes():
                raise ArithmeticError("The FP32 witness changed a physical packet")
            alt_lp=normalized(alt[:val])
            alt_kl[r]=np.sum(np.exp(alt_lp)*(alt_lp-lq),axis=1)
            p_alt,alt_rel,_=certified_softmax(alt[:val])
            alt_bound=shifted_enclosure(pair_sum(p_alt*fixed_d),error_budgets(q[champ],q[runner],partitions[champ],partitions[runner],alt_rel))
            witness_gaps.append(alt_bound)
            witness_rows.append((name,s,pos,record["range_sha256"],hashlib.sha256(alt.tobytes()).hexdigest(),
                                 hashlib.sha256(alt_bytes).hexdigest(),len(rearrangement[1]),int(np.sum(alt!=external_full)),
                                 *alt_bound,*alt_kl[r]))
            for i,j in combinations(range(len(names)),2):
                coeff=difference(q[i],q[j])
                olt,oht,mi,ma,rl,rh = contrast(pkt, scheme, q[i], q[j], partitions[i], partitions[j], p, prel,coeff)
                check_lo, check_hi = observed[name,s,pos,names[i],names[j]]
                rl,rh = max(rl,check_lo), min(rh,check_hi)
                if rl > rh:
                    raise ArithmeticError("Independently computed exact-replay enclosures are disjoint")
                mi,ma = min(mi,rh), max(ma,rl)
                pmi,pma=permutation_extrema(rearrangement,p,coeff[0],error_budgets(q[i],q[j],partitions[i],partitions[j],prel),coeff[1])
                pmi,pma=min(pmi,rh),max(pma,rl)
                if pmi<olt or pma>oht:
                    raise ArithmeticError("FP32 witness and outer bounds disagree")
                outer[case_index,s,i,j], outer[case_index,s,j,i] = oht,-olt
                inner[case_index,s,i,j], inner[case_index,s,j,i] = ma,-mi
                perm[case_index,s,i,j], perm[case_index,s,j,i] = pma,-pmi
                true_hi[case_index,s,i,j], true_hi[case_index,s,j,i] = rh,-rl
                true_lo[case_index,s,i,j], true_lo[case_index,s,j,i] = rl,-rh
                pair_rows.append((name,s,pos,names[i],names[j],olt,oht,mi,ma,pmi,pma,rl,rh))
        print(f"Verified packet and both teacher streams for {case_index+1}/{len(cases)} cases", flush=True)
    means = [[math.fsum(sums[h,:,i])/len(specs) for i in range(len(names))] for h in range(2)]
    pairs = []
    for i,j in combinations(range(len(names)),2):
        gaps = [math.fsum(sums[h,:,i]-sums[h,:,j])/len(specs) for h in range(2)]
        pairs.append(dict(a=names[i], b=names[j], external=gaps[0], local=gaps[1],
                          change=gaps[1]-gaps[0], reversed=gaps[0]*gaps[1]<0))
    thresholds = len(specs)*GRID//GAMMA_DEN
    case_names = [c[0] for c in cases]
    actual_lower=aggregate(true_lo, False)
    possible = minimum(actual_lower, aggregate(inner, False), thresholds, names, case_names)
    fp32_possible = minimum(actual_lower, aggregate(perm,False), thresholds,names,case_names)
    categorical = minimum(actual_lower, aggregate(np.maximum(inner,perm),False), thresholds,names,case_names)
    proven = minimum(aggregate(true_hi, True), aggregate(outer, True), thresholds, names, case_names)
    if any(x["reads"] is None or (proven["reads"] is not None and x["reads"]>proven["reads"]) for x in (possible,fp32_possible,categorical)):
        raise ArithmeticError("Inconsistent hindsight certificate limits")
    alt_means=[math.fsum(alt_kl[:,i])/len(specs) for i in range(len(names))]
    def describe_gap(lows,highs):
        N=len(lows)
        lower=sum(integer_bound(x,False) for x in lows)
        upper=sum(integer_bound(x,True) for x in highs)
        denominator=GRID*N
        if lower*GAMMA_DEN >= denominator:
            status="positive material"
        elif upper*GAMMA_DEN <= -denominator:
            status="negative material"
        elif lower*GAMMA_DEN > -denominator and upper*GAMMA_DEN < denominator:
            status="below material threshold"
        else:
            status="threshold unresolved"
        return dict(lower_numerator=lower,upper_numerator=upper,denominator=denominator,status=status)
    actual_gap=describe_gap(true_lo[:,:,champ,runner].ravel(),true_hi[:,:,champ,runner].ravel())
    alternate_gap=describe_gap(*zip(*witness_gaps))
    witness=dict(incumbent=rank[0],rival=rank[1],actual_ranking=rank,actual_gap=actual_gap,
                 alternative_ranking=sorted(names,key=lambda c:(alt_means[names.index(c)],c)),
                 alternative_mean=dict(zip(names,alt_means)),alternative_gap=alternate_gap,
                 same_packet_rows=len(witness_rows),changed_logits=sum(row[7] for row in witness_rows))
    result = dict(candidate_sha256=hashes, selection_sha256=digest_file(selection),
                  packet_sha256=digest_file(raw_packet), opened_table_sha256=digest_file(opened_path), denominator=DEN, aggregate_grid=GRID,
                  gamma="1/10000", external_winners=[c for c,v in zip(names, means[0]) if v==min(means[0])],
                  local_winners=[c for c,v in zip(names, means[1]) if v==min(means[1])],
                  external_mean=dict(zip(names, means[0])), local_mean=dict(zip(names, means[1])),
                  pair_gaps=pairs, pair_reversals=sum(x["reversed"] for x in pairs),
                  largest_absolute_gap_change=max(abs(x["change"]) for x in pairs),
                  inner_infeasible_rows=invalid, subsets_per_candidate=2**len(cases),
                  hindsight_dyadic_lower=possible,hindsight_fp32_permutation_lower=fp32_possible,
                  hindsight_categorical_combined_lower=categorical,hindsight_upper=proven,
                  fp32_exact_minimum=fp32_possible["reads"] if fp32_possible["reads"] == proven["reads"] else None,
                  categorical_exact_minimum=categorical["reads"] if categorical["reads"] == proven["reads"] else None,
                  paired_fp32_witness=witness)
    out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        staging = Path(temp)
        write_csv(staging/"sensitivity-scores.csv", ["case","stratum","position","candidate","external_kl","local_kl"],positions)
        write_csv(staging/"attainable-bounds.csv", ["case","stratum","position","a","b","outer_min_lower","outer_max_upper",
                  "dyadic_min_upper","dyadic_max_lower","permuted_min_upper","permuted_max_lower","replayed_lower","replayed_upper"],pair_rows)
        write_csv(staging/"fp32-witness.csv",["case","stratum","position","original_f32_sha256","alternative_f32_sha256",
                  "packet_sha256","movable_coordinates","changed_logits","gap_lower","gap_upper",*names],witness_rows)
        (staging/"sensitivity.json").write_text(json.dumps(result, indent=2,allow_nan=False)+"\n", encoding="utf-8")
        for path in staging.iterdir():
            path.replace(out/path.name)
    return result


def self_test():
    """Test only generated logits and exact integer simplex witnesses."""
    from decimal import Decimal, localcontext
    from itertools import permutations
    rng = np.random.default_rng(20261207)
    rounded,tail=difference(np.array([2.**-101,2.**-100]), np.ones(2))
    assert rounded[0]==rounded[1] and list(coefficient_order(rounded,tail))==[1,0]
    # Each tail vertex uses as many capped coordinates as possible, one partial
    # coordinate if needed, and the lower bound elsewhere. Enumerate their placements.
    z = np.array([.83,.42,.11,-.09,-.13,-.4,-.9,-1.3], dtype="<f4")
    pkt = certificate_packet(z, 3)
    scheme, reason = inner_masses(pkt, len(z))
    assert reason is None
    ids, head, tail, cap, full, last = scheme
    tail_ids = np.where(tail)[0]
    a,b = [rng.integers(-20,20,len(z)).astype(float) for _ in range(2)]
    d=b-a
    vals = []
    for order in permutations(tail_ids):
        numer = np.ones(len(z),dtype=np.int64)
        numer[ids] = head
        for j in order[:full]:
            numer[j] += cap
        if last:
            numer[order[full]] += last
        assert sum(map(int,numer)) == DEN and min(numer) > 0
        recovered_ids = np.argsort(-numer,kind="stable")[:len(ids)]
        assert np.array_equal(ids,recovered_ids)
        assert np.array_equal(numer[ids]//2048,pkt["ticks"])
        vals.append(sum(int(x)*int(y) for x,y in zip(numer,d)))
    exact_min, exact_max = min(vals)/DEN, max(vals)/DEN
    lo,hi = witness_values(scheme, d)
    assert abs(lo-exact_min)<2e-14 and abs(hi-exact_max)<2e-14
    p,rel,_ = certified_softmax(z)
    bounds = contrast(pkt, scheme,a,b,certified_softmax(a)[2],certified_softmax(b)[2],p,rel)
    with localcontext() as ctx:
        ctx.prec=85
        def weights(v):
            return [Decimal.from_float(float(x)).exp() for x in v]
        shift=sum(weights(a)).ln()-sum(weights(b)).ln()
        weights_z=weights(z)
        exact=sum(x*Decimal(int(y)) for x,y in zip(weights_z,d))/sum(weights_z)+shift
        L,H,inner_min_upper,inner_max_lower,opened_lo,opened_hi=map(Decimal.from_float,bounds)
        assert L<=min(vals)/Decimal(DEN)+shift<=inner_min_upper
        assert inner_max_lower<=max(vals)/Decimal(DEN)+shift<=H
        assert opened_lo<=exact<=opened_hi
    # A highly concentrated teacher leaves too little tail mass for this interior choice.
    bad=certificate_packet(np.array([100.,0.,-1.,-2.],dtype="<f4"),2)
    sch,why=inner_masses(bad,4)
    assert sch is None and why
    packet512=certificate_packet(rng.normal(size=700).astype("<f4"),512)
    sch,why=inner_masses(packet512,700)
    assert why is None and len(sch[0])==512
    tie=np.array([4.,4.,2.,2.,2.,1.,0.,-1.,-2.],dtype="<f4")
    pkt=certificate_packet(tie,3)
    p,rel,_=certified_softmax(tie)
    perm=permutable(tie,p,pkt)
    aa=-np.arange(len(tie),dtype=float)
    bb=np.zeros(len(tie))
    d=bb-aa
    budget=error_budgets(aa,bb,certified_softmax(aa)[2],certified_softmax(bb)[2],rel)
    min_upper,max_lower=permutation_extrema(perm,p,d,budget)
    alternative=rearranged_teacher(tie,perm,d)
    assert np.array_equal(alternative[:5],tie[:5]) and not np.array_equal(alternative,tie)
    assert certificate_packet(alternative,3).tobytes()==pkt.tobytes()
    exacts=[]
    with localcontext() as ctx:
        ctx.prec=65
        shift=sum(weights(aa)).ln()-sum(weights(bb)).ln()
        for permuted in permutations(tie[5:]):
            v=weights(np.concatenate((tie[:5],permuted)))
            exacts.append(sum(x*int(y) for x,y in zip(v,d))/sum(v)+shift)
        vals=weights(alternative)
        got=sum(x*int(y) for x,y in zip(vals,d))/sum(vals)+shift
        assert len(set(exacts))>1 and abs(got-max(exacts))<Decimal("1e-60")
        assert Decimal.from_float(min_upper)>=min(exacts) and Decimal.from_float(max_lower)<=max(exacts)
    equal=certificate_packet(np.ones(8,dtype="<f4"),3)
    pp,_,_=certified_softmax(np.ones(8))
    assert len(permutable(np.ones(8),pp,equal)[1])==0
    for x in (1.e-4,-1.e-4,np.nextafter(0.,1.),np.nextafter(-2.,-np.inf)):
        assert integer_bound(x,False)/GRID<=x<=integer_bound(x,True)/GRID
    n,m=6,3
    names=["a","b","c"]
    cases=list("123456")
    actual=rng.integers(-20,20,size=(n,m,m))
    hidden=actual+rng.integers(1,24,size=actual.shape)
    for i in range(m):
        actual[:,i,i]=hidden[:,i,i]=0
    answer=minimum(actual,hidden,20,names,cases)
    for i,name in enumerate(names):
        permitted=[]
        for mask in range(1<<n):
            sums=[sum(int((actual if mask&(1<<c) else hidden)[c,i,j]) for c in range(n)) for j in range(m)]
            if max(sums)<=20:
                permitted.append(mask.bit_count())
        reported=answer["by_candidate"][name]
        assert (reported["reads"] if reported else None)==(min(permitted) if permitted else None)
    # A threshold exactly on the boundary is a valid non-strict certificate.
    observed=np.zeros((21,2,2),dtype=np.int64)
    hidden=np.ones_like(observed)
    for i in range(2):
        hidden[:,i,i]=0
    assert minimum(observed,hidden,1,["a","b"],list(range(21)))["reads"]==20
    print("Verified 120 integer tail placements, 24 FP32 tail permutations with a boundary tie, fallback, physical K=512, and every subset of synthetic 6- and 21-case panels.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=DEFAULT)
    parser.add_argument("--scores",type=Path,default=Path("results/market"))
    parser.add_argument("--out",type=Path,default=Path("results/market"))
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        self_test()
    else:
        run(args.root,args.scores,args.out)
