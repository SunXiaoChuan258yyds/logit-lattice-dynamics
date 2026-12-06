"""Check whether every pair of reads on a realized packet admits an opposite verdict."""
import argparse
import csv
import gzip
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from phase_read import generator, layout, pack

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("distilgpt2", "opt-125m", "pythia-1b")
BUDGET = 0.01
GUARD = 1e-9


def prefix_witnesses(p, lo, hi):
    flexible = np.flatnonzero(hi > lo)
    width = hi[flexible] - lo[flexible]
    key = lo[flexible] + np.log(np.expm1(width) / width)
    ascending = flexible[np.argsort(key, kind="stable")]
    gain = p * np.exp(lo) * np.expm1(hi - lo)
    cost = p * (hi - lo)
    base = np.sum(p * np.expm1(lo))
    mean = np.sum(p * lo)
    witnesses = []
    for order, select in ((ascending, np.argmin), (ascending[::-1], np.argmax)):
        values = np.log1p(base + np.r_[0., np.cumsum(gain[order])])
        values -= mean + np.r_[0., np.cumsum(cost[order])]
        selected = order[:int(select(values))]
        error = lo.copy()
        error[selected] = hi[selected]
        witnesses.append(error)
    return witnesses


def opposite_margin(p, actual, witness, pairs, actual_accepts):
    starts = np.arange(0, len(p), 64)
    base_exp = np.sum(p * np.expm1(witness))
    base_mean = np.sum(p * witness)
    change = actual - witness
    dz = np.add.reduceat(p * np.exp(witness) * np.expm1(change), starts)
    dm = np.add.reduceat(p * change, starts)
    i, j = pairs
    losses = np.log1p(base_exp + dz[i] + dz[j]) - (base_mean + dm[i] + dm[j])
    if actual_accepts:
        return float(np.min(losses) - BUDGET)
    return float(BUDGET - np.max(losses))


def read_observations(directory, model):
    with gzip.open(directory / (model + ".csv.gz"), mode="rt", newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if float(r["budget"]) == BUDGET and r["writer"] == "shared" and r["method"] == "phase"]
    keyed = {(r["article"], int(r["position"]), int(r["rep"])): r for r in rows}
    if len(rows) != len(keyed):
        raise ValueError("Duplicate registered packet observations")
    return keyed


def examine(cache, directory, model):
    observations = read_observations(directory, model)
    with np.load(cache / ("joint-" + model + ".npz"), allow_pickle=False) as data:
        clean = data["scores"]
        documents = data["article_id"]
        positions = data["position"]
    records = []
    doc_outcomes = {}
    packet_file = cache / ("phase-" + model + ".bin")
    stream = packet_file.open("rb") if packet_file.exists() else nullcontext(None)
    groups = (clean.shape[1] + 63) // 64
    pairs = np.triu_indices(groups, k=1)
    with stream as packets:
        for i, (source, document, position) in enumerate(zip(clean, documents, positions, strict=True)):
            document = str(document)
            position = int(position)
            p, low_codes, lo, hi, fractions = layout(source)
            witnesses = prefix_witnesses(p, lo, hi)
            for rep in range(4):
                row = observations.pop((document, position, rep))
                phase = generator(model, document, position, rep, "shared").random()
                bits = phase >= 1 - fractions
                body = pack(low_codes + bits.astype(np.uint8))
                digest = hashlib.sha256(body).hexdigest()
                if digest != row["sha256"]:
                    raise ValueError("Seed replay differs from the published packet checksum")
                if packets is not None:
                    packets.seek((8 * i + 2 * rep) * len(body))
                    if packets.read(len(body)) != body:
                        raise ValueError("Committed packet bytes differ from the replay")
                actual = np.where(bits, hi, lo)
                actual_kl = float(np.log1p(np.sum(p * np.expm1(actual))) - np.sum(p * actual))
                if abs(actual_kl - float(row["realized_kl"])) > 1e-10:
                    raise ValueError("Decoded KL differs from the published score")
                actual_accepts = actual_kl < BUDGET
                witness = witnesses[1 if actual_accepts else 0]
                margin = opposite_margin(p, actual, witness, pairs, actual_accepts)
                excluded = abs(actual_kl - BUDGET) > GUARD and margin > GUARD
                phase_decides = int(row["read"]) <= 2 and row["status"] in ("accept", "reject")
                if phase_decides and (row["status"] == "accept") != actual_accepts:
                    raise ValueError("Incorrect registered phase verdict")
                doc_outcomes.setdefault(document, []).append(int(excluded and phase_decides))
                records.append(dict(article=document, position=position, rep=rep, sha256=digest,
                                    actual_accepts=actual_accepts, phase_decides_by_two=phase_decides,
                                    product_excluded_by_two=excluded,
                                    opposite_margin_floor_micronats=int(np.floor(1e6 * margin))))
    if observations:
        raise ValueError("Registered packets absent from the supplied clean rows")
    rates = np.array([np.mean(v) for _, v in sorted(doc_outcomes.items())])
    rng = np.random.default_rng(15113)
    sampled = rng.integers(0, len(rates), (4000, len(rates)))
    ci = np.quantile(rates[sampled].mean(axis=1), [.025, .975])
    return dict(groups=groups, distinct_pairs=len(pairs[0]), documents=len(rates),
                draws=len(records), product_excluded=sum(r["product_excluded_by_two"] for r in records),
                phase_decided=sum(r["phase_decides_by_two"] for r in records),
                both=sum(r["product_excluded_by_two"] and r["phase_decides_by_two"] for r in records),
                both_document_percentile_95=ci.tolist(), packets=records)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=ROOT / "build" / "strong-cache",
                    help="Directory containing clean joint-MODEL.npz files and optionally phase-MODEL.bin")
    ap.add_argument("--observations", type=Path, default=ROOT / "results" / "phase-read")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "phase-read" / "two-block.json")
    args = ap.parse_args()
    out = dict(budget=BUDGET, guard_nat=GUARD, arithmetic="binary64",
               description="Exploratory witnesses. For each pair, overwrite that pair in the same opposite-decision witness with the realized codes.",
               bootstrap="4000 percentile resamples over lexicographically sorted article IDs; seed 15113",
               models={})
    for model in MODELS:
        item = examine(args.cache, args.observations, model)
        out["models"][model] = item
        print(model, item["product_excluded"], item["phase_decided"], item["both"], flush=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

