"""Physical two-read ambiguity under a separate unknown phase in each 64-code block."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from phase_read import generator, layout, pack
from two_block_lower import BUDGET, GUARD, MODELS, ROOT, read_observations


def support(p, lo, hi, fraction):
    k = len(p)
    g = (k + 63) // 64

    def blocks(a, fill=0.0):
        return np.pad(a, (0, (-k) % 64), constant_values=fill).reshape(g, 64)

    w = blocks(p)
    lower = blocks(lo)
    upper = blocks(hi)
    cuts = blocks(1 - fraction, 1.0)
    order = np.argsort(cuts, axis=1, kind="stable")
    t = np.take_along_axis(cuts, order, axis=1)
    legal = np.column_stack(
        (
            np.ones(g, dtype=bool),
            (t < 1) & np.column_stack((t[:, :-1] < t[:, 1:], np.ones(g, dtype=bool))),
        )
    )
    diff = upper - lower
    base = (w * np.expm1(lower)).sum(axis=1)
    dm = (w * lower).sum(axis=1)

    def walk(start, inc):
        ordered = np.take_along_axis(inc, order, axis=1)
        return start[:, None] + np.column_stack((np.zeros(g), np.cumsum(ordered, axis=1)))

    a = walk(base, w * np.exp(lower) * np.expm1(diff))
    m = walk(dm, w * diff)
    return w, lower, upper, cuts, t, legal, a, m


def row_witnesses(p, lo, hi, fraction):
    w, lower, upper, cuts, t, legal, a, m = support(p, lo, hi, fraction)
    g = len(w)
    ix = np.arange(g)
    out = {}
    seen = set()

    def add(name, states):
        states = states.astype(np.uint8)
        key = states.tobytes()
        if key in seen:
            return
        seen.add(key)
        if not np.all(legal[ix, states]):
            raise ValueError("Nonexistent block phase state")
        phase = np.where(states == 0, 0.0, t[ix, np.maximum(0, states.astype(int) - 1)])
        bits = phase[:, None] >= cuts
        err = np.where(bits, upper, lower)
        z = (w * np.expm1(err)).sum(axis=1)
        mean = (w * err).sum(axis=1)
        if np.max(np.abs(a[ix, states] - z)) > 1e-10 or np.max(np.abs(m[ix, states] - mean)) > 1e-10:
            raise ValueError("Cumulative support differs from actual legal block codes")
        out[name] = (
            z,
            mean,
            float(np.log1p(z.sum()) - mean.sum()),
            hashlib.sha256(states.tobytes()).hexdigest(),
        )

    # Every row-shared phase is also a legal choice of the independent block phases.
    selectable = np.flatnonzero((fraction > 0) & (1 - fraction < 1))
    so = selectable[np.argsort(1 - fraction[selectable], kind="stable")]
    threshold = 1 - fraction[so]
    end = np.r_[True, threshold[:-1] < threshold[1:], True] if len(so) else np.ones(1, bool)
    score = (
        np.log1p(
            np.sum(p * np.expm1(lo)) + np.r_[0.0, np.cumsum((p * np.exp(lo) * np.expm1(hi - lo))[so])]
        )
        - np.sum(p * lo)
        - np.r_[0.0, np.cumsum((p * (hi - lo))[so])]
    )
    for name, fn, masked in [("shared_min", np.argmin, np.inf), ("shared_max", np.argmax, -np.inf)]:
        slot = int(fn(np.where(end, score, masked)))
        phase = threshold[slot - 1] if slot else 0.0
        add(name, np.sum(t <= phase, axis=1))
    # All-low and all-high (where flexible) are legal within every block.
    high = (t < 1).sum(axis=1)
    aa = a[ix, high] - a[:, 0]
    mm = m[ix, high] - m[:, 0]
    slope = np.divide(aa, mm, out=np.zeros(g), where=mm > 0)
    for name, order, fn in [
        ("group_extrema_min", np.argsort(slope, kind="stable"), np.argmin),
        ("group_extrema_max", np.argsort(-slope, kind="stable"), np.argmax),
    ]:
        scores = (
            np.log1p(a[:, 0].sum() + np.r_[0.0, np.cumsum(aa[order])])
            - m[:, 0].sum()
            - np.r_[0.0, np.cumsum(mm[order])]
        )
        states = np.zeros(g, int)
        idx = order[: int(fn(scores))]
        states[idx] = high[idx]
        add(name, states)
    # Choose independent legal block states against a tangent, then update the tangent.
    # These are feasible packets even if the iteration never solves a global extremum.
    for direction, fn, mask in [("min", np.argmin, np.inf), ("max", np.argmax, -np.inf)]:
        for si, c0 in enumerate((0.0, -0.1, 0.1, -0.25, 0.25, -0.55, 0.55, -1.0, 1.0)):
            c = c0
            prev = None
            for it in range(4):
                states = fn(np.where(legal, np.exp(-c) * a - m, mask), axis=1)
                if prev is not None and np.array_equal(states, prev):
                    break
                add(f"{direction}_{si}_{it}", states)
                prev = states
                c = float(np.log1p(a[ix, states].sum()))
    return out


def pair_evidence(actual_z, actual_m, accepts, candidates, pairs, return_state=False):
    left, right = pairs
    total = len(left)
    best = np.full(total, -np.inf)
    todo = np.arange(total)
    used = []
    order = sorted(candidates, key=lambda s: candidates[s][2], reverse=accepts)
    for name in order:
        z, m, _, _ = candidates[name]
        delta_z = actual_z - z
        delta_m = actual_m - m
        z0 = z.sum()
        m0 = m.sum()
        if len(used):
            # A valid score range over pairs; a candidate outside the required side can be skipped.
            if accepts and np.log1p(z0 + 2 * delta_z.max()) - m0 - 2 * delta_m.min() <= BUDGET + GUARD:
                continue
            if (
                not accepts
                and z0 + 2 * delta_z.min() > -1
                and np.log1p(z0 + 2 * delta_z.min()) - m0 - 2 * delta_m.max() >= BUDGET - GUARD
            ):
                continue
        i, j = left[todo], right[todo]
        losses = np.log1p(z0 + delta_z[i] + delta_z[j]) - m0 - delta_m[i] - delta_m[j]
        opposite = losses - BUDGET if accepts else BUDGET - losses
        best[todo] = np.maximum(best[todo], opposite)
        used.append(name)
        todo = todo[best[todo] <= GUARD]
        if not len(todo):
            break
    tight = int(np.argmin(best))
    result = dict(
        all_pairs=not len(todo),
        covered_pairs=int(total - len(todo)),
        distinct_pairs=int(total),
        min_opposite_margin_nat=float(best[tight]),
        tight_pair=[int(left[tight]), int(right[tight])],
        witness_names=used,
    )
    return (result, best, todo) if return_state else result


class FixedPairBounds:
    """Reuse the original block hulls, omitting the edges of fixed blocks from the merge."""

    def __init__(self, p, lo, hi, fr):
        from block_support import _boundary

        self.p = p
        self.lo = lo
        self.hi = hi
        self.fr = fr
        w, _, _, _, self.t, self.legal, self.a, self.m = support(p, lo, hi, fr)
        self.g = len(w)
        choices = [np.flatnonzero(row) for row in self.legal]
        # Subtract the fixed block mass from each ordinate. Translation preserves each hull.
        points = [np.column_stack((self.m[k, v], self.a[k, v])) for k, v in enumerate(choices)]
        self.edges = []
        for upper in (False, True):
            start, edges = _boundary(points, upper)
            initial = np.array([choices[k][s] for k, s in enumerate(start)])
            slopes, block, state, dx, dy = zip(*edges) if edges else ([], [], [], [], [])
            self.edges.append(
                (
                    initial,
                    np.array(slopes),
                    np.asarray(block, int),
                    np.array([choices[k][s] for k, s in zip(block, state)], int),
                    np.array(dx),
                    np.array(dy),
                )
            )

    def bound(self, pair, actual_state, need_max):
        initial, slopes, idx, local, dx, dy = self.edges[int(need_max)]
        initial = initial.copy()
        rows = np.arange(self.g)
        omitted = np.asarray(pair, int)
        initial[omitted] = actual_state[omitted]
        keep = (idx != pair[0]) & (idx != pair[1])
        blocks = idx[keep]
        states = local[keep]
        z0 = self.a[rows, initial].sum()
        m0 = self.m[rows, initial].sum()
        ez = z0 + np.r_[0.0, np.cumsum(dy[keep])]
        mn = m0 + np.r_[0.0, np.cumsum(dx[keep])]
        f = np.log1p(ez) - mn
        v = int(np.argmax(f) if need_max else np.argmin(f))
        best_state = initial.copy()
        np.maximum.at(best_state, blocks[:v], states[:v])
        bound = float(f[v])
        value = bound
        if need_max:
            s = slopes[keep]
            b = np.flatnonzero(((1 + ez[:-1]) < s) & (s < (1 + ez[1:])))
            if len(b):
                k = int(b[0])
                frac = 1 - (1 + ez[k]) / s[k]
                bound = max(bound, float(np.log(s[k]) - mn[k] - frac))
                split = blocks[k]
                c = initial.copy()
                np.maximum.at(c, blocks[:k], states[:k])
                az = self.a[rows, c].sum() - self.a[split, c[split]]
                am = self.m[rows, c].sum() - self.m[split, c[split]]
                scores = np.where(
                    self.legal[split], np.log1p(az + self.a[split]) - am - self.m[split], -np.inf
                )
                r = int(np.argmax(scores))
                if scores[r] > value:
                    c[split] = r
                    best_state = c
                    value = float(scores[r])
        phase = np.where(best_state == 0, 0.0, self.t[rows, np.maximum(best_state - 1, 0)])
        errors = np.where(np.repeat(phase, 64)[: len(self.p)] >= 1 - self.fr, self.hi, self.lo)
        starts = np.arange(0, len(errors), 64)
        z = np.add.reduceat(self.p * np.expm1(errors), starts)
        m = np.add.reduceat(self.p * errors, starts)
        checked = float(np.log1p(z.sum()) - m.sum())
        if abs(value - checked) > 1e-10:
            raise ValueError("Hull witness and physically legal phases disagree")
        return (
            z,
            m,
            checked,
            (max(bound, checked) if need_max else min(bound, checked)),
            hashlib.sha256(best_state.astype(np.uint8).tobytes()).hexdigest(),
        )


def refine(model, cache, first):
    from collections import Counter

    data = np.load(cache / f"joint-{model}.npz", allow_pickle=False)
    scores = data["scores"]
    docs = data["article_id"]
    positions = data["position"]
    groups = (scores.shape[1] + 63) // 64
    pairs = np.triu_indices(groups, k=1)
    starts = np.arange(0, scores.shape[1], 64)
    left, right = pairs
    cases = {(r["article"], r["position"], r["rep"]): r for r in first["packets"]}
    results = Counter()
    for z, doc, pos in zip(scores, docs, positions, strict=True):
        doc = str(doc)
        pos = int(pos)
        records = [cases[doc, pos, rep] for rep in range(4)]
        candidates = None
        if all(r["block_excluded_by_two"] for r in records):
            continue
        p, _, lo, hi, fr = layout(z)
        hull = FixedPairBounds(p, lo, hi, fr)
        for rep, r in enumerate(records):
            if r["block_excluded_by_two"]:
                continue
            u = generator(model, doc, pos, rep, "shared").random()
            actual_state = (hull.t <= u).sum(axis=1)
            e = np.where(u >= 1 - fr, hi, lo)
            az = np.add.reduceat(p * np.expm1(e), starts)
            am = np.add.reduceat(p * e, starts)
            accepts = r["actual_accepts"]
            pair = r["tight_pair"]
            steps = []
            best = todo = None
            for iteration in range(12):
                wz, wm, wval, bound, sha = hull.bound(pair, actual_state, accepts)
                if max(np.max(np.abs(az[pair] - wz[pair])), np.max(np.abs(am[pair] - wm[pair]))) > 1e-11:
                    raise ValueError("Witness changed one of the two confirmed groups")
                step = dict(
                    pair=list(map(int, pair)),
                    feasible_kl=wval,
                    conditional_bound=bound,
                    phase_state_hash=sha,
                )
                steps.append(step)
                # Rejection by a conditioned minimum, acceptance by a conditioned relaxed upper bound.
                certifies = bound < BUDGET - GUARD if accepts else bound > BUDGET + GUARD
                if certifies:
                    results["particular_decisive_pair"] += 1
                    r["particular_decisive_pair"] = True
                    break
                opposite = wval > BUDGET + GUARD if accepts else wval < BUDGET - GUARD
                if not opposite:
                    results["hull_gap_or_tie"] += 1
                    break
                if best is None:
                    if candidates is None:
                        candidates = row_witnesses(p, lo, hi, fr)
                    old, best, todo = pair_evidence(
                        az, am, accepts, candidates, pairs, return_state=True
                    )
                    if old["covered_pairs"] != r["covered_pairs"]:
                        raise ValueError("Initial coverage changed")
                i, j = left[todo], right[todo]
                dz = az - wz
                dm = am - wm
                loss = np.log1p(wz.sum() + dz[i] + dz[j]) - wm.sum() - dm[i] - dm[j]
                new = loss - BUDGET if accepts else BUDGET - loss
                best[todo] = np.maximum(best[todo], new)
                todo = todo[best[todo] <= GUARD]
                step["remaining_pairs"] = len(todo)
                if not len(todo):
                    r["block_excluded_by_two"] = True
                    r["all_pairs"] = True
                    results["additional_all_pairs"] += 1
                    break
                ix = todo[np.argmin(best[todo])]
                pair = [int(left[ix]), int(right[ix])]
            if best is not None:
                r["initial_covered_pairs"] = r["covered_pairs"]
                r["covered_pairs"] = int(len(left) - len(todo))
                ix = int(np.argmin(best))
                r["min_opposite_margin_nat"] = float(best[ix])
                r["tight_pair"] = [int(left[ix]), int(right[ix])]
            r["conditional_hull_checks"] = steps
    initial = first["block_excluded"]
    first["initial_block_excluded"] = initial
    first["initial_both"] = first["both"]
    first["refinement_counts"] = dict(results)
    rec = first["packets"]
    v = np.asarray([r["block_excluded_by_two"] and r["phase_decides_by_two"] for r in rec])
    ids = np.asarray([r["article"] for r in rec])
    rates = np.array([v[ids == d].mean() for d in sorted(set(ids))])
    sample = np.random.default_rng(15113).integers(0, len(rates), (4000, len(rates)))
    first["block_excluded"] = sum(r["block_excluded_by_two"] for r in rec)
    first["both"] = int(v.sum())
    first["both_document_percentile_95"] = np.quantile(
        rates[sample].mean(axis=1), [0.025, 0.975]
    ).tolist()
    return add_checks(model, cache, first)


def add_checks(model, cache, item):
    """Check every reported category and independently replay the smallest conditional margins."""
    from block_support import block_bounds, phase_block_support

    packets = item["packets"]
    excluded = [r for r in packets if r["block_excluded_by_two"]]
    certified = [r for r in packets if r.get("particular_decisive_pair", False)]
    if any(r.get("particular_decisive_pair", False) for r in excluded):
        raise ValueError("Contradictory packet verdict")
    if any(
        r["covered_pairs"] != r["distinct_pairs"] or r["min_opposite_margin_nat"] <= GUARD
        for r in excluded
    ):
        raise ValueError("Incomplete universal two-read exclusion")

    def decisive_margin(r):
        b = r["conditional_hull_checks"][-1]["conditional_bound"]
        return BUDGET - b if r["actual_accepts"] else b - BUDGET

    if any(decisive_margin(r) <= GUARD for r in certified):
        raise ValueError("Conditional verdict lacks the reporting guard")
    data = np.load(cache / f"joint-{model}.npz", allow_pickle=False)
    clean = data["scores"]
    ix = {
        (str(a), int(p)): i
        for i, (a, p) in enumerate(zip(data["article_id"], data["position"], strict=True))
    }
    checked = []
    for side in (True, False):
        subset = sorted((r for r in certified if r["actual_accepts"] == side), key=decisive_margin)[:2]
        for r in subset:
            p, _, lo, hi, fr = layout(clean[ix[r["article"], r["position"]]])
            u = generator(model, r["article"], r["position"], r["rep"], "shared").random()
            e = np.where(u >= 1 - fr, hi, lo)
            step = r["conditional_hull_checks"][-1]
            pair = step["pair"]
            points = []
            for b, i in enumerate(range(0, len(p), 64)):
                sl = slice(i, i + 64)
                if b in pair:
                    points.append(np.array([[np.sum(p[sl] * e[sl]), np.sum(p[sl] * np.exp(e[sl]))]]))
                else:
                    points.append(phase_block_support(p[sl], lo[sl], hi[sl], fr[sl]))
            fresh = block_bounds(points)
            value = fresh.upper_bound if side else fresh.minimum
            distance = abs(value - step["conditional_bound"])
            if distance > 1e-10:
                raise ValueError("Independent conditional block-support calculation disagrees")
            checked.append(
                dict(
                    article=r["article"],
                    position=r["position"],
                    rep=r["rep"],
                    pair=pair,
                    conditional_side="upper" if side else "minimum",
                    absolute_difference=distance,
                )
            )
    item["conditional_verification"] = checked
    item["has_a_certifying_pair"] = len(certified)
    item["unclassified_packets"] = len(packets) - len(excluded) - len(certified)
    item["all_pointwise_two_read_certificates_classified"] = item["unclassified_packets"] == 0
    item["smallest_all_pairs_opposite_margin_nat"] = min(
        (r["min_opposite_margin_nat"] for r in excluded), default=None
    )
    item["smallest_particular_pair_decision_margin_nat"] = min(
        (decisive_margin(r) for r in certified), default=None
    )
    return item


def examine(model, cache, directory):
    obs = read_observations(directory, model)
    file = cache / f"phase-{model}.bin"
    data = np.load(cache / f"joint-{model}.npz", allow_pickle=False)
    scores = data["scores"]
    docs = data["article_id"]
    positions = data["position"]
    groups = (scores.shape[1] + 63) // 64
    pairs = np.triu_indices(groups, k=1)
    starts = np.arange(0, scores.shape[1], 64)
    records = []
    sources = []
    with file.open("rb") if file.exists() else nullcontext(None) as stream:
        for rid, (score, doc, pos) in enumerate(zip(scores, docs, positions, strict=True)):
            doc = str(doc)
            pos = int(pos)
            p, codes, lo, hi, fr = layout(score)
            candidates = row_witnesses(p, lo, hi, fr)
            sources.append(
                dict(
                    article=doc,
                    position=pos,
                    state_vector_sha256={name: item[3] for name, item in candidates.items()},
                )
            )
            for rep in range(4):
                row = obs.pop((doc, pos, rep))
                phase = generator(model, doc, pos, rep, "shared").random()
                bits = phase >= 1 - fr
                body = pack(codes + bits.astype(np.uint8))
                sha = hashlib.sha256(body).hexdigest()
                if sha != row["sha256"]:
                    raise ValueError("Packet digest mismatch")
                if stream is not None:
                    stream.seek((8 * rid + 2 * rep) * len(body))
                    stored = stream.read(len(body))
                    if stored != body:
                        raise ValueError("Physical packet bytes differ")
                e = np.where(bits, hi, lo)
                az = np.add.reduceat(p * np.expm1(e), starts)
                am = np.add.reduceat(p * e, starts)
                kl = float(np.log1p(az.sum()) - am.sum())
                accept = kl < BUDGET
                if abs(kl - float(row["realized_kl"])) > 1e-10:
                    raise ValueError("Different realized KL")
                result = pair_evidence(az, am, accept, candidates, pairs)
                phase_two = int(row["read"]) <= 2 and row["status"] in ("reject", "accept")
                if phase_two and (row["status"] == "accept") != accept:
                    raise ValueError("Incorrect registered verdict")
                result.update(
                    article=doc,
                    position=pos,
                    rep=rep,
                    sha256=sha,
                    actual_kl=kl,
                    actual_accepts=accept,
                    phase_decides_by_two=phase_two,
                    block_excluded_by_two=bool(result["all_pairs"] and abs(kl - BUDGET) > GUARD),
                )
                records.append(result)
    if obs:
        raise ValueError("Unmatched registered rows")
    both = np.array([r["phase_decides_by_two"] and r["block_excluded_by_two"] for r in records])
    ids = np.array([r["article"] for r in records])
    means = np.array([both[ids == k].mean() for k in sorted(set(ids))])
    draw = np.random.default_rng(15113).integers(0, len(means), (4000, len(means)))
    return dict(
        draws=len(records),
        groups=groups,
        distinct_pairs=len(pairs[0]),
        physical_bytes_checked=file.exists(),
        phase_decided=sum(r["phase_decides_by_two"] for r in records),
        block_excluded=sum(r["block_excluded_by_two"] for r in records),
        both=int(both.sum()),
        both_document_percentile_95=np.quantile(means[draw].mean(axis=1), [0.025, 0.975]).tolist(),
        packets=records,
        rows=sources,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=ROOT / "build/strong-cache")
    ap.add_argument("--observations", type=Path, default=ROOT / "results/phase-read")
    ap.add_argument("--out", type=Path, default=ROOT / "results/phase-read/block-phase.json")
    ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    ap.add_argument(
        "--initial-result",
        type=Path,
        help="Reuse the initial witness pass before conditioning a hull on difficult observed pairs.",
    )
    args = ap.parse_args()
    report = dict(
        budget=BUDGET,
        guard_nat=GUARD,
        arithmetic="binary64",
        contract="An arbitrary separate phase in each 64-code block. Every exhibited state uses a legal phase. For each queried pair replace those complete blocks by the actual codes.",
        interpretation="Counts are sufficient lower bounds on packets impossible to certify with any two reads under this contract. A missing witness is inconclusive. A reported particular decisive pair is an existential retrospective result; it does not give the reader a deployable selection rule.",
        bootstrap="4000 paired article resamples, seed 15113; eight draws per article.",
        models={},
    )
    for name in args.models:
        initial = (
            json.loads(args.initial_result.read_text(encoding="utf8"))["models"][name]
            if args.initial_result
            else examine(name, args.cache, args.observations)
        )
        if "initial_block_excluded" in initial:
            raise ValueError("The optional input must contain the initial, unrefined witness results")
        report["models"][name] = refine(name, args.cache, initial)
        x = report["models"][name]
        print(
            name,
            x["block_excluded"],
            x["phase_decided"],
            x["both"],
            x["both_document_percentile_95"],
            x["refinement_counts"],
            flush=True,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
