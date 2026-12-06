"""Exploratory equal-byte stratification diagnostic using the frozen transfer panels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from paired_reference import PACK, SEEDS, normalized, read_row, write_row
from transfer_packets import ROOT, digest, rows_lfm, rows_qwen


def run(mode, cache, original, out):
    source, domain = (rows_lfm, 1) if mode == "lfm" else (rows_qwen, 2)
    positions = json.loads((original / "positions.json").read_text(encoding="utf8"))
    with np.load(original / "scores.npz", allow_pickle=False) as archive:
        truth = archive["truth"][:, 0].mean(axis=0)
        pairs = archive["pairs"]
    sums = {}
    witnesses = {}
    n = 0
    for meta, z, candidates, anchor in source(cache):
        if meta != positions[n]:
            raise ValueError(f"Unexpected row order at {n}")
        blobs = write_row(z, meta["physical"], domain, anchor, stratified=True)
        scores, _ = read_row(blobs, normalized(candidates), anchor)
        for name, packet in blobs.items():
            if len(packet) != SEEDS * PACK:
                raise ValueError(f"Layout changed for {name}")
            if name not in sums:
                sums[name] = np.zeros((SEEDS, len(truth)))
                witnesses[name] = hashlib.sha256()
            sums[name] += scores[name]
            witnesses[name].update(packet[:PACK])
        n += 1
        if n % 128 == 0:
            print(f"{mode}: {n} rows", flush=True)
    if n != len(positions):
        raise ValueError("Incomplete panel")
    a, b = pairs.T
    best = int(truth.argmin())
    target = truth[a] - truth[b]
    records = []
    methods = {}
    for name, total in sums.items():
        means = total / n
        errors = (means[:, a] - means[:, b]) - target
        reversed_pairs = (means[:,a] - means[:,b]) * target < 0
        material = reversed_pairs & (np.abs(target) >= .0001)
        choice = means.argmin(axis=1)
        regret = truth[choice] - truth[best]
        methods[name] = dict(gap_rmse=float(np.sqrt(np.mean(errors**2))),
            mean_regret=float(regret.mean()), worst_regret=float(regret.max()),
            mean_reversals=float(reversed_pairs.sum(1).mean()),
            mean_material_reversals=float(material.sum(1).mean()),
            correct_choice_rate=float(np.mean(choice == best)),
            deploy_seed0_choice=int(choice[0]), deploy_seed0_regret=float(regret[0]))
        for seed in range(SEEDS):
            records.append(dict(method=name,seed=seed,choice=int(choice[seed]),
                regret=float(regret[seed]),reversals=int(reversed_pairs[seed].sum()),
                material=int(material[seed].sum()),gap_rmse=float(np.sqrt(np.mean(errors[seed]**2)))))
    report = dict(status="exploratory after primary protocol and results", mode=mode,
        row_count=n, candidate_count=len(truth), true_best=best, pairs=len(pairs), packet_seeds=SEEDS,
        bytes_per_row=PACK, base_scores_sha256=digest(original/"scores.npz"),
        stratification="One independent 53-bit integer per equal-probability stratum, vocabulary ID order",
        seed0_packet_stream_sha256={k:v.hexdigest() for k,v in witnesses.items()}, methods=methods)
    out.mkdir(parents=True,exist_ok=True)
    (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    with (out/"seed-results.csv").open("w",encoding="utf8",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["lfm","qwen"])
    ap.add_argument("--cache",type=Path)
    ap.add_argument("--original",type=Path)
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    tag=args.mode
    run(tag,args.cache or ROOT/"build"/("lfm-transfer" if tag=="lfm" else "qwen-public-transfer"),
        args.original or ROOT/"results"/("transfer-packets-"+tag),
        args.out or ROOT/"results"/("transfer-strata-"+tag))

