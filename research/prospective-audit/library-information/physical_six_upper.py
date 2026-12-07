"""Audit the two six-bit upper gaps using the purchased prefix and pinned writer contract."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent / "native"
sys.path[:0] = [str(NATIVE / "fullword/normalizer"), str(NATIVE)]
from normalizer import PeakBox, candidate_parts, header_mass, header_radius
from panel_reader import prefix_rows
import ucrt_log


def upper64(x):
    return math.nextafter(float(x), math.inf)


def dual_bound(d, lo, hi, order, L, U):
    """Each returned bound works for the entire branch; prices need no accuracy assumption."""
    norm = float(np.max(np.abs(d)))
    assert len(d) <= 250000 and norm < 1024 and 0 < L <= U
    # Three trial prices: slopes at either mass limit, and the unconstrained box ratio.
    targets = np.cumsum((hi - lo)[order]) + np.sum(lo)
    prices = [float(d[order[min(int(np.searchsorted(targets, m)), len(d) - 1)]]) for m in (L, U)]
    price = 0.
    for _ in range(6):
        weights = np.where(d >= price, hi, lo)
        price = float(np.sum(d * weights) / np.sum(weights))
    prices.append(price)
    # At n <= 250000 even a sequential sum has gamma_n < 2.8e-11.
    # 2^-30 covers the subtraction, products, summation and rounding of the guard.
    # Double precision underflow from these fixed panel inputs is immaterial relative to the guard.
    total_upper = upper64(np.sum(hi) * (1. + 2.**-30))
    assert total_upper >= 1.e-6
    bounds = []
    for k in prices:
        slopes = d - k
        h = float(np.sum(np.where(slopes >= 0, hi, lo) * slopes))
        H = upper64(h + 2.**-30 * (1. + norm + abs(k)) * total_upper)
        bounds.append(upper64(k + upper64(H / (L if H >= 0 else U))))
    return min(bounds)


def run(raw_root):
    descriptor = json.loads((HERE / "six-bit-inputs.json").read_bytes())
    n, v = descriptor["rows"], descriptor["vocab"]
    cell = {"absolute_rows": list(range(n)), "prefix_bytes": {"6": descriptor["prefix_bytes"]},
            "prefix_sha256": {"6": descriptor["prefix_sha256"]}}
    packet = raw_root / "qwen-stress/native/cell-0.rbp"
    rows, paid = prefix_rows(packet, cell, v, 6, descriptor["meta_sha256"])
    log_record = ucrt_log.capture()
    assert ucrt_log.assess(log_record) is not None
    cap = raw_root / "qwen-stress/capture"
    candidates = {}
    for name in ("artemis", "unsloth", "rom"):
        p = cap / (name + ".npy")
        with p.open("rb") as f:
            digest = hashlib.sha256()
            for block in iter(lambda: f.read(2**20), b""):
                digest.update(block)
            assert digest.hexdigest() == descriptor["candidate_sha256"][name]
        candidates[name] = np.load(p, mmap_mode="r", allow_pickle=False)
        assert candidates[name].shape == (n, v) and candidates[name].dtype == np.float32
    radius = header_radius(6.e-6, 1.e-7, v)
    pairs = (("artemis", "unsloth"), ("unsloth", "rom"))
    by_pair = {a + "-" + b: [] for a, b in pairs}
    scales, headers, anchors = [], [], []
    for row in range(n):
        (s, h), codes = rows[row]
        assert 2.**-30 <= s <= 32/65535 and abs(h) <= 64 and abs(-16-h) + radius < 64
        scales.append(s)
        headers.append(h)
        box = PeakBox(s, codes, 6)
        anchors.append(len(box.eligible))
        L, U = header_mass(h, radius)
        for a, b in pairs:
            d, offset = candidate_parts(candidates[a][row], candidates[b][row])
            order = np.argsort(-d, kind="stable")
            branches = []
            for i, m in zip(box.eligible, box.anchor):
                lo = box.lo.copy()
                lo[i] = m
                branches.append(dual_bound(d, lo, box.hi, order, L, U))
            by_pair[a + "-" + b].append(upper64(offset[1] + max(branches)))
    means = {k: upper64(sum(map(Fraction, vals), Fraction()) / n) for k, vals in by_pair.items()}
    assert all(x < 0 for x in means.values())
    return {"paid_bytes": paid, "prefix_sha256": descriptor["prefix_sha256"], "rows": n, "vocab": v,
            "scale_range": [min(scales), max(scales)], "header_range": [min(headers), max(headers)],
            "anchors_range": [min(anchors), max(anchors)], "header_log_mass_radius": radius,
            "ucrt_dll_sha256": log_record["dll_sha256"], "round": log_record["fegetround"],
            "log_dispatch": log_record["dispatch"], "mean_upper": means, "row_upper": by_pair}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    evidence = run(args.raw_root)
    args.out.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(evidence["mean_upper"])
