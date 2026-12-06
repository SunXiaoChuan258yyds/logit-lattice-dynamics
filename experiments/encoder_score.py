"""Score AG News adjacent-code and sparse-tail packets with document-paired inference."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from encoder_grid import RULES
from storage_logits import MANIFESTS, ROOT, file_sha, write_json

OUT = ROOT / "results/encoder"
ALL = (*RULES, "topk")
COMMON = ("e4m3fn", "i8", "bf16", "f32")
BUDGETS = (0.002, 0.01, 0.03)


def estimate(point, samples):
    a, b = np.quantile(samples, [0.025, 0.975])
    return dict(mean=float(point), lo=float(a), hi=float(b))


def score(model, draws):
    provenance = json.loads((OUT / f"{model}-run.json").read_text(encoding="utf8"))
    path = OUT / f"{model}-rows.csv.gz"
    if file_sha(path) != provenance["observations_sha256"]:
        raise ValueError("Wrong packet observations")
    keys = [(w, r) for w in (2, 3, 4) for r in ALL] + [(0, r) for r in COMMON]
    with gzip.open(path, "rt", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    by_id = {}
    idx = {k: i for i, k in enumerate(keys)}
    fields = ("nbytes", "kl", "hard", "prep_ms", "encode_ms", "decode_ms", "roundtrip_ms")
    for row in rows:
        doc, position, key = row["document"], int(row["position"]), (int(row["width"]), row["rule"])
        i = idx[key]
        if (doc, position, i) in by_id:
            raise ValueError("Duplicate candidate")
        if key[0] > 0 and (len(row["packet_sha256"]) != 64 or int(row["packet_sha256"], 16) < 0):
            raise ValueError("Invalid packed output digest")
        by_id[doc, position, i] = [float(row[f]) if row[f] else np.nan for f in fields]
    docs = sorted({k[0] for k in by_id})
    vocab = int(rows[0]["vocab"])
    n = len(docs) * 8
    if len(docs) != 128 or len(rows) != n * len(keys):
        raise ValueError("Unexpected panel dimensions")
    data = np.array(
        [[[by_id[d, pos, i] for i in range(len(keys))] for pos in range(8, 65, 8)] for d in docs]
    ).reshape(n, len(keys), len(fields))
    x = {f: data[:, :, j] for j, f in enumerate(fields)}

    def summary(v):
        article = v.reshape(128, 8).mean(axis=1)
        return estimate(article.mean(), (draws * article).sum(axis=1) / 128)

    def ratio(d, c):
        a = d.reshape(128, 8).mean(axis=1)
        b = c.reshape(128, 8).mean(axis=1)
        return estimate(1 - a.mean() / b.mean(), 1 - (draws * a).sum(axis=1) / (draws * b).sum(axis=1))

    result = dict(rows=n, vocabulary=vocab, widths={}, budgets={}, primary_predictions={})
    for w in (2, 3, 4):
        tab = {}
        ix = idx[w, "exact"]
        err = x["kl"][:, ix]
        for r in ALL:
            i = idx[w, r]
            kl = x["kl"][:, i]
            hard = x["hard"][:, i]
            if r in RULES and np.any(err > kl + 1e-10):
                raise ValueError("Adjacent optimum violated")
            if not np.array_equal(x["nbytes"][:, i], x["nbytes"][:, ix]):
                raise ValueError("Unequal byte budgets")
            tab[r] = {
                "kl": summary(kl),
                "hard": summary(hard),
                "max_kl": float(kl.max()),
                "median_kl": float(np.median(kl)),
                "max_target_excess": float(hard.max()),
                "storage_bits": float(np.mean(8 * x["nbytes"][:, i] / vocab)),
                "hits": {str(b): int(np.sum(kl <= b)) for b in BUDGETS},
                "exact_relative_gain": ratio(err, kl),
                "exact_minus_rule_target": summary(x["hard"][:, ix] - hard),
                "n_target_increases_over_1e_minus10": int(np.sum(x["hard"][:, ix] - hard > 1e-10)),
                "max_exact_minus_rule_target": float(np.max(x["hard"][:, ix] - hard)),
                "exact_minus_rule_kl": summary(err - kl),
                "median_ms": {
                    f: float(np.median(x[f][:, i]))
                    for f in ("prep_ms", "encode_ms", "decode_ms", "roundtrip_ms")
                },
            }
        result["widths"][str(w)] = tab
    for b in BUDGETS:
        choices = {}
        table = {}
        for r in (*ALL, "extended"):
            candidates = [
                i
                for i, (w, s) in enumerate(keys)
                if w == 0 or s == r or (r == "extended" and s in ("exact", "topk"))
            ]
            # On an equal-byte tie the candidate menu order is U2,U3,U4 and within width exact before top-k.
            candidates = np.array(candidates)
            valid = x["kl"][:, candidates] <= b
            best = candidates[np.argmin(np.where(valid, x["nbytes"][:, candidates], np.inf), axis=1)]
            get = lambda matrix: matrix[np.arange(n), best]
            bits = get(x["nbytes"]) * 8 / vocab
            actual = get(x["kl"])
            h = get(x["hard"])
            choices[r] = bits
            if np.any(actual > b):
                raise ValueError("Oracle packet exceeded budget")
            table[r] = dict(
                bits=summary(bits),
                kl=summary(actual),
                hard=summary(h),
                max_kl=float(actual.max()),
                formats={
                    f"{w}:{s}": int(np.sum(best == i))
                    for i, (w, s) in enumerate(keys)
                    if np.any(best == i)
                },
            )
        table["paired_savings_against_exact_menu"] = {
            r: summary(bits - choices["exact"]) for r, bits in choices.items() if r != "exact"
        }
        result["budgets"][str(b)] = table
    e = result["widths"]["4"]
    c = result["budgets"]["0.01"]["paired_savings_against_exact_menu"]["nearest"]
    result["primary_predictions"] = dict(
        P1=e["nearest"]["exact_relative_gain"]["mean"] >= 0.15,
        P2=e["midpoint"]["exact_relative_gain"]["mean"] <= 0.01,
        P3=c["mean"] >= 0.15,
    )
    return result, docs


def summarize():
    ids = np.random.default_rng(20261208).integers(0, 128, size=(4000, 128))
    draws = np.array([np.bincount(r, minlength=128) for r in ids])
    results = {}
    reference = None
    for model in MANIFESTS:
        result, docs = score(model, draws)
        if reference is not None and docs != reference:
            raise ValueError("Unpaired model documents")
        results[model] = result
        reference = docs
    gates = {
        k: sum(m["primary_predictions"][k] for m in results.values()) >= needed
        for k, needed in [("P1", 2), ("P2", 3), ("P3", 2)]
    }
    return dict(models=results, predictions=gates, unit="document", draws=4000, seed=20261208)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT / "summary.json")
    args = ap.parse_args()
    write_json(args.out, summarize())
    print(args.out)
