"""Retrospective diagnostics on the two named public panels; no target data input."""
import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RESULT = Path(os.environ.get("OLD_MARKET_RESULTS", HERE.parents[2] / "results"))
ALPHA = 0.1


def records(path):
    with path.open(encoding="utf8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_qwen(*, truth=True):
    src = RESULT / "market"
    public = json.loads((src / "fixed-orders.json").read_bytes())
    ids = public["methods"]["initial_runner_up"]["case_order"]
    incumbent, *rivals = public["candidate_order"]
    grid = 1 << 40
    shape = (len(ids), len(rivals))
    lo, hi, opened, proxy = [np.zeros(shape) for _ in range(4)]
    for name in (("contrasts", "opened-bounds") if truth else ("contrasts",)):
        for row in records(src / (name + ".csv")):
            if incumbent not in (row["a"], row["b"]):
                continue
            direct = row["a"] == incumbent
            index = ids.index(row["case"]), rivals.index(row["b"] if direct else row["a"])
            sign = 1 if direct else -1
            low, high = (float(row[k]) for k in ("lower", "upper"))
            low, high = (low, high) if direct else (-high, -low)
            if name == "contrasts":
                lo[index] += math.floor(low * grid)
                hi[index] += math.ceil(high * grid)
                proxy[index] += sign * float(row["uniform512"]) * grid
            else:
                opened[index] += math.ceil(high * grid)
    return lo, hi, np.minimum(opened, hi), proxy, math.floor(public["aggregate_denominator"] / 10000)


def load_lfm(*, truth=True):
    src = RESULT / "market_cross_family"
    order = json.loads((src / "order.json").read_bytes())
    ids = order["static_order"]
    incumbent, *rivals = order["point_ranking"]
    shape = (len(ids), len(rivals))
    lo, hi, opened, proxy = [np.zeros(shape) for _ in range(4)]
    for row in records(src / "article-bounds.csv"):
        index = ids.index(row["article"]), rivals.index(row["rival"])
        lo[index], hi[index] = (int(row[k]) for k in ("unopened_lo", "unopened_hi"))
        if truth:
            opened[index] = int(row["opened_hi"])
    grid = 1 << 40
    # Published source reader on the allowed BF16 point packets.
    # Its FP32 unnormalised raw512 arithmetic differs from the registered
    # normalized float64 reader. No dense or floor field is read.
    for row in records(RESULT / "lfm-transfer-cpu" / "measurements.csv"):
        model = row["variant"]
        if model in (incumbent, *rivals):
            i = ids.index(row["doc"])
            value = float(row["raw512"]) * grid
            if model == incumbent:
                proxy[i, :] += value
            else:
                proxy[i, rivals.index(model)] -= value
    return lo, hi, np.minimum(hi, opened), proxy, (192 * grid) // 10000


def first(upper, threshold):
    passes = np.flatnonzero(np.max(upper, axis=1) <= threshold)
    return int(passes[0]) if len(passes) else len(upper)


def trajectory(hi, new):
    return hi.sum(0) + np.vstack([np.zeros(hi.shape[1]), np.cumsum(new-hi, axis=0)])


def outliers(n, m):
    if not 0 < m <= n:
        raise ValueError("invalid simple random pilot size")
    # Strict-tail inversion with alpha=1/10, using exact integers.
    return max(k for k in range(n-m+1) if 10 * math.comb(n-k, m) > math.comb(n, m))


def rows(n, cutoff, forced, m, rng):
    random_part = np.sort(rng.choice(np.arange(forced, cutoff), size=m-forced, replace=False))
    pilot = np.concatenate([np.arange(forced), random_part])
    random_frame = np.arange(forced, cutoff)
    mask = np.isin(np.arange(n), pilot)
    return pilot, random_part, random_frame, mask


def extremes(lo, hi, x, p, frame, random_part, known, schedule, k, valid):
    # Casewise maximum ratio controls every rival at every prefix on one event.
    cap = np.maximum(hi-p, p-lo)
    observed = np.flatnonzero(known)
    assert np.array_equal(observed, np.sort(schedule[:len(observed)])) or np.array_equal(schedule, np.arange(len(lo)))
    if len(observed) and ((x[observed] > hi[observed]).any() or (x[observed] < lo[observed]).any()):
        raise ValueError("out of interval")
    s = 0.
    if valid:
        ratio = np.zeros_like(x[random_part])
        np.divide(np.abs(x[random_part]-p[random_part]), cap[random_part], out=ratio, where=cap[random_part]>0)
        s = float(np.max(ratio))
    lucky = np.isin(np.arange(len(lo)), frame) & ~known
    low, high = lo.copy(), hi.copy()
    if valid:
        # Slack around floating operations, in integer ticks.
        low[lucky] = np.maximum(lo[lucky], np.floor(np.nextafter(p[lucky]-s*cap[lucky], -np.inf))-2)
        high[lucky] = np.minimum(hi[lucky], np.ceil(np.nextafter(p[lucky]+s*cap[lucky], np.inf))+2)
    low[known], high[known] = x[known], x[known]
    low_sum = trajectory(hi[schedule], low[schedule])
    high_sum = trajectory(hi[schedule], high[schedule])
    if valid and k:
        for t in range(1, len(lo)+1):
            prefix = schedule[:t]
            prefix = prefix[lucky[prefix]]
            if len(prefix):
                low_sum[t] -= np.sort(low[prefix]-lo[prefix], axis=0)[-k:].sum(0)
                high_sum[t] += np.sort(hi[prefix]-high[prefix], axis=0)[-k:].sum(0)
    return low_sum, high_sum


def summarize(vals):
    a = np.asarray(vals, dtype=float)
    return [round(float(v), 4) for v in np.quantile(a, [.1, .5, .9], method="inverted_cdf")]


def study(name, loader, draws):
    lo, hi, x, p, threshold = loader()
    assert ((lo <= x) & (x <= hi)).all()
    p = np.clip(p, lo, hi)
    n = len(x)
    width = hi-lo
    midpoint = lo+width/2
    plain = first(trajectory(hi, x), threshold)
    point0 = first(trajectory(hi, p), threshold)
    mid0 = first(trajectory(hi, midpoint), threshold)
    results = []
    for frac in (.125, .25):
        m = math.ceil(n*frac)
        for design in ("uniform", "localized", "head_then_localized"):
            cutoff = n if design == "uniform" else min(n, max(m, point0+math.ceil(n/5)))
            f = m//2 if design == "head_then_localized" else 0
            k = outliers(cutoff-f, m-f)
            rng = np.random.default_rng(20261207)
            stats = {}
            for trial in range(draws):
                pilot, draw, frame, known = rows(n, cutoff, f, m, rng)
                schedules = {"static":np.arange(n), "pilot_first":np.concatenate([pilot, np.flatnonzero(~known)])}
                for policy, schedule in schedules.items():
                    truth = first(trajectory(hi[schedule], x[schedule]), threshold)
                    # Forecast is issued only after the full batch of m has been paid.
                    floor = m if policy == "pilot_first" else 0
                    truth = max(floor, truth)
                    stat = stats.setdefault(policy, {})
                    stat.setdefault("true", []).append(truth)
                    for label, guesses in (("packet", p), ("mid", midpoint)):
                        corrected = guesses.copy()
                        corrected[known] = x[known]
                        t = max(floor, first(trajectory(hi[schedule], corrected[schedule]), threshold))
                        stat.setdefault(label+"_point_error", []).append(abs(t-truth))
                        # Fit per-rival normalized residuals on the probability sample only.
                        ratios = np.zeros_like(x[draw])
                        np.divide(x[draw]-guesses[draw], width[draw], out=ratios, where=width[draw]>0)
                        fitted = guesses.copy()
                        fitted[frame] = np.clip(guesses[frame]+width[frame]*ratios.mean(0), lo[frame], hi[frame])
                        fitted[known] = x[known]
                        t = max(floor, first(trajectory(hi[schedule], fitted[schedule]), threshold))
                        stat.setdefault(label+"_calibrated_error", []).append(abs(t-truth))
                        correction = ratios.mean(0)
                        typical_variance = (1-len(draw)/len(frame))*ratios.var(0,ddof=1)/len(draw) if len(draw)>1 else np.full(len(correction),np.inf)
                        reliability = np.zeros_like(correction)
                        np.divide(typical_variance, correction**2, out=reliability, where=correction!=0)
                        reliability = np.where(correction==0,0,np.clip(1-reliability,0,1))
                        for variant, scale in (("half",.5),("shrunk",reliability)):
                            fitted = guesses.copy()
                            fitted[frame] = np.clip(guesses[frame]+width[frame]*correction*scale,lo[frame],hi[frame])
                            fitted[known] = x[known]
                            t = max(floor, first(trajectory(hi[schedule],fitted[schedule]),threshold))
                            stat.setdefault(label+"_"+variant+"_error",[]).append(abs(t-truth))
                        # Survey regression difference estimator (Horvitz-Thompson residual).
                        # A static prefix is fixed before the pilot. For pilot-first this
                        # row is recorded only as a plug-in predictor, not as unbiased.
                        weighted = guesses.copy()
                        weighted[pilot[:f]] = x[pilot[:f]]
                        weighted[draw] += (x[draw]-guesses[draw])*len(frame)/len(draw)
                        if policy == "static" and cutoff == n:
                            t = first(trajectory(hi[schedule], weighted[schedule]), threshold)
                            stat.setdefault(label+"_HT_error", []).append(abs(t-truth))
                    for label, valid in (("logical", False), ("tolerance", True)):
                        l, h = extremes(lo, hi, x, p, frame, draw, known, schedule, k, valid)
                        lower, upper = max(floor, first(l, threshold)), max(floor, first(h, threshold))
                        if label == "logical":
                            assert lower <= truth <= upper
                        stat.setdefault(label+"_L", []).append(lower)
                        stat.setdefault(label+"_U", []).append(upper)
                        stat.setdefault(label+"_width", []).append(upper-lower)
                        stat.setdefault(label+"_coverage", []).append(lower <= truth <= upper)
                        if label == "tolerance":
                            basewidth = stat["logical_width"][-1]
                            stat.setdefault("width_reduction", []).append(basewidth-(upper-lower))
            for policy, metrics in stats.items():
                values={key: (round(float(np.mean(arr)),5) if key.endswith("coverage") else summarize(arr)) for key, arr in metrics.items()}
                values.update({k+"_mean":round(float(np.mean(metrics[k])),5) for k in metrics if k.endswith(("_error","_width"))})
                results.append(dict(design=design, policy=policy, m=m, block=cutoff, forced=f, max_unobserved_violations=k, **values))
    return dict(panel=name, n=n, true_static=plain, packet_point=point0, midpoint_point=mid0, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=256)
    args=parser.parse_args()
    results={"usage":"Historical exploration, independent pilot redraws within each fixed public panel, no blind prediction.", "alpha":ALPHA, "draws":args.draws,"summaries":"10/50/90 percentiles of pilot redraws; coverage is a mean; N+1 denotes no fixed-incumbent certificate.", "panels":[study("Qwen", load_qwen, args.draws), study("LFM", load_lfm, args.draws)]}
    (HERE/"old-panels.json").write_text(json.dumps(results, indent=2)+"\n", encoding="utf8")
