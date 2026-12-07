"""Use the same general row reader on 96 physical alternatives and one all-original panel."""
import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import struct
import sys

import numpy as np

from peak_support import PeakBox, candidate_parts, certify_packed_row, pair_from_parts
from native_intervals import WIDTHS
from progressive import pack_part, unpack_part

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "geometry" / "progressive"))
from visible_prefix_audit import PUBLIC_CANDIDATES, WRITER_ROWS, true_gap


def response_sections(hex_row):
    payload = bytes.fromhex(hex_row)
    code = np.frombuffer(payload[8:], "<u2")
    sections = []
    old = 0
    for width in WIDTHS:
        step = width - old
        sections.append(pack_part((code >> (16-width)) & ((1 << step)-1), step))
        old = width
    return payload[:8], sections


def read_visible(row_header, bought_sections, d, offset):
    scale, _ = struct.unpack("<ff", row_header)
    high = np.zeros(len(d), dtype="<u2")
    old = 0
    for bits, raw in zip(WIDTHS, bought_sections):
        step = bits - old
        assert len(raw) == (len(high) * step + 7) // 8
        high = (high << step) | unpack_part(raw, step, len(high))
        old = bits
    return pair_from_parts(PeakBox(scale, high, old), d, offset)


def minimum_cost(upper, physical_types, prices, denom):
    # Per document, one of five levels may be bought. Keep the smallest exact
    # numerator of the released upper means at each integer budget.
    states = {0: 0}
    for row_type in physical_types:
        after = {}
        for units, numer in states.items():
            for s, price in enumerate(prices):
                b, val = units + price, numer + upper[row_type][s]
                if b not in after or val < after[b]:
                    after[b] = val
        states = after
    return min((b for b, n in states.items() if 10000*n <= len(physical_types)*denom), default=None)


def check_multiple_possible_peaks():
    bits = 4
    box = PeakBox(2**-13, np.array([15, 15, 15, 14, 0]), bits)
    diffs = [np.array(x) for x in [(1., -4., -2., 3., -6.), (-1., -1., -1., 1., 1.),
                                   (0., 0., 0., 0., 0.), (100., -100., 4., 1., 70.)]]
    for d in diffs:
        vals = []
        physical_order = []
        for j, k in enumerate(box.eligible):
            low = box.lo.copy()
            low[k] = box.anchor[j]
            for weights in product(*zip(low, box.hi)):
                weights = list(map(Fraction.from_float, weights))
                vals.append(sum(w*float_d for w, float_d in zip(weights, map(Fraction.from_float, d))) / sum(weights))
            for top in (box.anchor[j], box.hi[k]):
                low = box.lo.copy()
                high = np.minimum(box.hi, top)
                low[k] = high[k] = top
                for weights in product(*zip(low, high)):
                    weights = list(map(Fraction.from_float, weights))
                    physical_order.append(sum(w*x for w, x in zip(weights, map(Fraction.from_float, d))) / sum(weights))
        assert min(physical_order) == min(vals) and max(physical_order) == max(vals)
        assert -Fraction.from_float(box.upper(-d)) <= min(vals) <= max(vals) <= Fraction.from_float(box.upper(d))
    return len(diffs) * len(box.eligible) * (32 + 2*32)


def run():
    d, offset = candidate_parts(*(np.frombuffer(x, "<f4") for x in PUBLIC_CANDIDATES))
    physical = list(map(response_sections, WRITER_ROWS))
    assert len({(h,s[0]) for h,s in physical}) == 1
    depths, uppers = [], []
    for (header, sections), raw in zip(physical, WRITER_ROWS):
        intervals = [read_visible(header, sections[:i+1], d, offset) for i in range(len(WIDTHS))]
        assert all(lo <= true_gap(raw) <= hi for lo, hi in intervals)
        native = bytes.fromhex(raw) + bytes(2)  # native odd-vocabulary padding word
        words = np.frombuffer(native, "<u2", count=7, offset=8)
        candidates = tuple(np.frombuffer(z, "<f4") for z in PUBLIC_CANDIDATES)
        for width in range(1, 17):
            high = words >> (16-width)
            wire_bits = [(int(word) >> shift) & 1 for word in high for shift in reversed(range(width))]
            packed = native if width == 16 else header + np.packbits(wire_bits).tobytes()
            expected = pair_from_parts(PeakBox(struct.unpack_from("<f", header)[0], high, width), d, offset)
            assert certify_packed_row(packed, width, *candidates) == expected
            if width in WIDTHS:
                assert expected == intervals[WIDTHS.index(width)]
        depths.append(intervals)
        uppers.append([Fraction.from_float(hi) for lo, hi in intervals])
    denom = max(x.denominator for row in uppers for x in row)
    assert all(denom % x.denominator == 0 for row in uppers for x in row)
    numerators = [[int(w*denom) for w in row] for row in uppers]
    _, sections = physical[0]
    prices = [4*sum(map(len, sections[1:s+1])) for s in range(len(WIDTHS))]
    # 44-byte RBP1 panel header, both float32 headers and four high bits on all 96 rows.
    initial = 44 + 96*(8+len(sections[0]))
    cases = []
    for row_type in range(5):
        locations = range(24) if row_type else [None]
        if row_type:
            old, change = physical[0][1], physical[row_type][1]
            first_distinct = next(i for i in range(5) if old[i] != change[i])
            assert first_distinct == row_type
        for doc in locations:
            panel = [0]*24
            if row_type:
                panel[doc] = row_type
            cost = minimum_cost(numerators, panel, prices, denom)
            actual = sum(Fraction.from_float(true_gap(WRITER_ROWS[i])) for i in panel) / 24
            assert (cost == prices[row_type] if row_type else cost is None)
            assert actual < -Fraction(1,10000) if row_type else actual > Fraction(1,10000)
            bound = ((23*uppers[0][0]+uppers[row_type][row_type])/24
                     if row_type else min(uppers[0]))
            assert bound < -Fraction(1,10000) if row_type else bound > Fraction(1,10000)
            cases.append({"swapped_type": row_type, "document": doc, "minimum_added_bytes": cost,
                          "first_certifying_depth": WIDTHS[row_type] if row_type else None,
                          "upper_at_single_distinguishing_purchase": float(bound) if row_type else None,
                          "offline_dense_gap": float(actual)})
    return {"source": "Five compiled b13032 scalar writer row payloads, repacked into RBP1 sections",
            "uniform_four_bit_initial_total": initial, "incremental_costs": prices,
            "row_bounds_at_each_depth": depths, "exact_multiple_peak_corner_checks": check_multiple_possible_peaks(),
            "certified": sum(c["minimum_added_bytes"] is not None for c in cases), "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = run()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    print("certified", data["certified"], "of", len(data["cases"]), "initial", data["uniform_four_bit_initial_total"],
          "bytes; minimum incremental", data["incremental_costs"][1:])
