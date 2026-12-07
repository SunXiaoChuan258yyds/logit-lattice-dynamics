"""Post hoc, packet-only evaluation of the maximum-conditioned support bound."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from peak_support import PeakBox, contrast_with_partitions, pair_from_parts
from market_score import certified_softmax
from panel_io import digest, lower_mean
from panel_reader import load_public, prefix_rows
from native_intervals import WIDTHS

HERE = Path(__file__).resolve().parent


def run(meta_file, candidates, packets, output, frozen=None):
    meta, manifest, arrays, hashes = load_public(meta_file, candidates, packets)
    names = sorted(arrays)
    pairs = list(combinations(names, 2))
    result = {"family": meta["family"], "vocab": manifest["vocab"], "candidate_sha256": hashes,
              "meta_sha256": digest(meta_file), "post_hoc": True, "cells": {}}
    for corpus, cell in manifest["cells"].items():
        ids = cell["absolute_rows"]
        norms = {i: {a: certified_softmax(arrays[a][i])[2] for a in names} for i in ids}
        stages = {}
        for bits in WIDTHS:
            seen, used = prefix_rows(packets / cell["progressive_file"], cell, manifest["vocab"], bits, manifest["meta_sha256"])
            vals = {pair: [] for pair in pairs}
            counts = []
            for i in ids:
                (scale, _), high = seen[i]
                box = PeakBox(scale, high, bits)
                counts.append(len(box.eligible) if box.lo is not None else None)
                z = {a: arrays[a][i].astype(np.float64) for a in names}
                for a, b in pairs:
                    d, off = contrast_with_partitions(z[a], z[b], norms[i][a], norms[i][b])
                    vals[a, b].append(pair_from_parts(box, d, off))
            intervals = {a+"/"+b: [lower_mean([x[0] for x in vals[a,b]], False),
                                    lower_mean([x[1] for x in vals[a,b]], True)] for a, b in pairs}
            regret = dict.fromkeys(names, 0.)
            for key, (lo, hi) in intervals.items():
                a, b = key.split("/")
                regret[a] = max(regret[a], hi)
                regret[b] = max(regret[b], -lo)
            stage = {"bytes": used, "prefix_sha256": cell["prefix_sha256"][str(bits)],
                     "eligible_peaks_per_row": counts, "physical_pair_intervals": intervals,
                     "strict_pairs": sum(lo > 0 or hi < 0 for lo, hi in intervals.values()),
                     "upper_regret": regret, "gamma_actions": [n for n in names if regret[n] <= 1e-4]}
            if frozen:
                ref = frozen / f"prefix-{bits}.json"
                original = json.loads(ref.read_bytes())
                assert original["candidate_sha256"] == hashes and original["meta_sha256"] == result["meta_sha256"]
                baseline = original["cells"][corpus]
                assert baseline["bytes_read"] == used
                old_width = sum(hi-lo for lo, hi in baseline["pair_intervals"].values())
                new_width = sum(hi-lo for lo, hi in intervals.values())
                displacements = [(lo-baseline["pair_intervals"][key][0], baseline["pair_intervals"][key][1]-hi)
                                 for key, (lo, hi) in intervals.items()]
                stage.update(frozen_comparator_sha256=digest(ref), frozen_strict_pairs=baseline["strict_decided_pairs"],
                             frozen_gamma_actions=baseline["certified_gamma_actions"],
                             sum_old_widths=old_width, sum_new_widths=new_width,
                             relative_summed_width_reduction=1-new_width/old_width,
                             least_endpoint_improvement=min(min(d) for d in displacements))
            stages[str(bits)] = stage
            print(meta["family"], corpus, bits, stage["strict_pairs"],
                  stage.get("relative_summed_width_reduction"), flush=True)
        result["cells"][corpus] = stages
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("meta", "candidates", "packets", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--frozen", type=Path, help="Optional sealed coordinate-box evidence for post hoc comparison")
    args = parser.parse_args()
    run(args.meta, args.candidates, args.packets, args.output, args.frozen)
