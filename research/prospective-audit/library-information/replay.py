"""Retrospective comparison of fixed release tables and arbitrary future pairs."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent
ROOT = AUDIT.parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from market_score import RECORD, certified_softmax, certificate_packet
from verified_storage import pair_sum

FAMILIES = ("pythia-160m", "granite-4.0-350m", "qwen-stress")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def inputs(family, base):
    if family == "qwen-stress":
        receipt = read(AUDIT / family / "predictions/packet-receipt.json")
        pred = read(AUDIT / family / "predictions/predictions.json")
        files = {f"{n}.npy": h for n, h in pred["inputs_sha256"]["candidates"].items()}
        files.update({"teacher.npy": receipt["teacher_sha256"], "head512.bin": receipt["strict_top512_sha256"]})
        folder = base / family / "capture"
    else:
        pred = read(AUDIT / "predictions" / family / "predictions.json")
        receipt = read(AUDIT / "results" / family / "report.json")
        files = {n: h for n, h in pred["input_sha256"].items() if n != "meta.json"}
        files["teacher.npy"] = receipt["teacher_npy_sha256"]
        folder = base / "prospective-captures" / family
    for name, expected in files.items():
        assert sha(folder / name) == expected, name
    arr = {n: np.load(folder / (n + ".npy"), mmap_mode="r", allow_pickle=False) for n in ["teacher", *pred["names"]]}
    teacher = arr.pop("teacher")
    assert all(a.shape == teacher.shape and a.dtype.str == "<f4" for a in [teacher, *arr.values()])
    head = np.fromfile(folder / "head512.bin", dtype=RECORD).reshape(len(teacher), 512)
    return teacher, arr, head, files


def audit_row(z, candidate_rows, packet, rerun_writer):
    order = np.argsort(-z, kind="stable")
    ids, tail = order[:512], order[512:]
    assert np.array_equal(ids, packet["id"])
    # Leave cutoff ties at their actual token IDs. Permuting strictly smaller
    # logits preserves both sorted head IDs and the exact softmax normalizer.
    movable = tail[z[tail] < z[ids[-1]]]
    alternative = z.copy()
    alternative[movable] = z[movable[::-1]]
    assert np.array_equal(np.sort(alternative, kind="stable"), z[order[::-1]])
    assert np.array_equal(np.argsort(-alternative, kind="stable")[:512], ids)
    p, relative, _ = certified_softmax(z)
    if rerun_writer:
        assert certificate_packet(z, 512, (p, relative, None)).tobytes() == packet.tobytes()
        assert certificate_packet(alternative, 512).tobytes() == packet.tobytes()
    # exp_hat's omitted mass is bounded by V exp(-512); a stable sorted
    # multiset receives identical exact softmax probabilities after permutation.
    assert len(p) <= 2**24 and relative < 1e-10 and len(ids) == 512
    rel = 2 * relative + 2**-40
    tiny = 2**-660
    p_tail = p[tail]
    mass = float(pair_sum(p_tail))
    cap = float(p[ids[-1]])
    assert cap > 1e-35
    m_lo = max(0., mass * (1-rel) - tiny)
    m_hi = min(1., mass * (1+rel) + tiny)
    c_lo, c_hi = cap * (1-rel), cap * (1+rel) + tiny
    k, files = len(tail), len(candidate_rows)
    r_hi = math.ceil(m_hi / c_lo)
    # Outward allowance in the squared sum includes rounding of the products,
    # balanced reductions, division, the represented softmax and omitted tail.
    squares_hi = float(pair_sum((p_tail / c_lo) * p_tail)) * (1+4*rel) + tiny
    bound_squares = m_lo - squares_hi - files*c_hi/4
    # A vertex in the actual response fiber uses at most ceil(M/c)+files-1 coordinates.
    start = min(k, r_hi+files-1)
    bound_support = float(pair_sum(p_tail[start:]))*(1-rel) - tiny
    anchored = max(0., max(bound_squares, bound_support) - 2**-45)
    # A conservative, integer improvement threshold from the original packet
    # alone. ceil(M/c) <= ceil((2^40 - sum ticks)/last tick).
    ticks = packet["ticks"]
    cutoff_floor = int(ticks[-1])
    upper_r = (2**40-int(ticks.sum())+cutoff_floor-1)//cutoff_floor if cutoff_floor else k
    threshold = max(0, k-2*upper_r+2) if 2*upper_r <= k else 0
    tv = float(pair_sum(np.abs(p[movable] - p[movable[::-1]])))/2
    tv_lo = max(0., tv-4*rel-tiny)
    # The following two-teacher illustration is an ordinary FP64 evaluation.
    # The exact bound for the actual release-score fiber above does not use it.
    p2 = p.copy()
    p2[movable] = p[movable[::-1]]
    scores = []
    for a in candidate_rows:
        a = np.asarray(a, dtype=np.float64)
        peak = a.max()
        logp = (a-peak) - np.log(np.exp(a-peak).sum(dtype=np.float64))
        scores.append([float(pair_sum(p*(-logp))), float(pair_sum(p2*(-logp)))])
    risk_det, risk_rnd = 0., 0.
    for u, v in itertools.combinations(scores, 2):
        g0, g1 = u[0]-v[0], u[1]-v[1]
        up, down = max(0., g0, g1), max(0., -g0, -g1)
        risk_det = max(risk_det, min(up, down))
        risk_rnd = max(risk_rnd, up*down/(up+down) if up+down else 0.)
    return {"floor_detecting_library": threshold, "anchored_tv_lower": anchored,
            "tail_mass_lo": m_lo, "tail_mass_hi": m_hi, "permutation_tv_lower": tv_lo,
            "finite_pair_regret": risk_det, "finite_pair_random_regret": risk_rnd,
            "pair_scores_cross_entropy": scores,
            "rewrote_both_packets": rerun_writer, "alternative_fp32_sha256": hashlib.sha256(alternative.tobytes()).hexdigest()}


def summarize(rows, gamma=1e-4):
    def median(key):
        return sorted(r[key] for r in rows)[(len(rows)-1)//2]
    return {
        "positions": len(rows),
        "lower_median_floor_detecting_library": median("floor_detecting_library"),
        "positions_with_positive_detecting_threshold": sum(r["floor_detecting_library"] > 0 for r in rows),
        "lower_median_anchored_tv": median("anchored_tv_lower"),
        "lower_median_anchored_fraction_of_mass": sorted(
            r["anchored_tv_lower"]/r["tail_mass_hi"] for r in rows)[(len(rows)-1)//2],
        "positions_anchored_unseen_det_exceeds_gamma": sum(r["anchored_tv_lower"]/2 > gamma for r in rows),
        "positions_anchored_unseen_random_exceeds_gamma": sum(r["anchored_tv_lower"]/4 > gamma for r in rows),
        "lower_median_permutation_tv": median("permutation_tv_lower"),
        "positions_permutation_fixed_det_exceeds_gamma": sum(r["finite_pair_regret"] > gamma for r in rows),
        "positions_permutation_fixed_random_exceeds_gamma": sum(r["finite_pair_random_regret"] > gamma for r in rows),
        "positions_permutation_unseen_det_exceeds_gamma": sum(r["permutation_tv_lower"]/2 > gamma for r in rows),
        "positions_permutation_unseen_random_exceeds_gamma": sum(r["permutation_tv_lower"]/4 > gamma for r in rows),
        "rewrote_both_packets": sum(r["rewrote_both_packets"] for r in rows),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root", type=Path, help="parent of prospective-captures and qwen-stress")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    if args.write and args.raw_root is None:
        ap.error("--write requires raw inputs")
    for family in FAMILIES:
        path = HERE / (family + ".json")
        if args.raw_root is not None:
            teacher, candidates, packets, files = inputs(family, args.raw_root)
            rows = []
            for i, z in enumerate(teacher):
                rows.append(audit_row(z, [a[i] for a in candidates.values()], packets[i], i == 0))
            obj = {"family": family, "names": list(candidates), "sha256": files,
                   "rewritten_writer_rows_zero_based": [0], "summary": summarize(rows), "rows": rows}
            if args.write:
                path.write_text(json.dumps(obj, indent=1, allow_nan=False)+"\n", encoding="utf-8")
            else:
                assert obj == read(path)
        else:
            obj = read(path)
            assert obj["summary"] == summarize(obj["rows"])
        print(family, json.dumps(obj["summary"]), flush=True)


if __name__ == "__main__":
    main()

