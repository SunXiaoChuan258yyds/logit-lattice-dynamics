"""Exhaustively verify packed adjacent codes and independently replay AG News outcomes."""

import argparse
import csv
import gzip
import itertools
import json
from pathlib import Path

import numpy as np

from encoder_grid import RULES, decode_tail, encode_grid, encode_tail, grid
from storage_logits import MANIFESTS, ROOT, write_json


def unpack(packet, n):
    width = packet[0]
    g = (n + 63) // 64
    end = 1 + g * 8
    meta = np.frombuffer(packet[1:end], dtype="<f4").reshape(-1, 2).astype(float)
    payload = int.from_bytes(packet[end:], "little")
    mask = (1 << width) - 1
    return np.array(
        [meta[i // 64, 0] + meta[i // 64, 1] * ((payload >> (i * width)) & mask) for i in range(n)]
    )


def exhaustive():
    rng = np.random.default_rng(20261208)
    worst = 0.0
    cases = 0
    vertices = 0
    for width in (2, 3, 4):
        mx = (1 << width) - 1
        for rep in range(16):
            n = 121 + rep % 8
            scale = np.repeat([0.25, 1.5], 64)[:n]
            values = rng.integers(0, mx + 1, size=n).astype(float) * scale
            values[[0, 64]] = 0
            values[[1, 65]] = mx * scale[[1, 65]]
            flex = np.array([3, 7, 12, 63, 66, 75, 86, 97])
            values[flex] = scale[flex] * (
                rng.integers(0, mx, size=len(flex))
                + rng.choice([0.01, 0.25, 0.5, 0.75, 0.99], len(flex))
            )
            if rep == 0:
                values.fill(2.0)
            y = values.astype(np.float32).astype(float)
            p = rng.dirichlet(np.ones(n))
            info = grid(y, values, p, width)
            ix = info["flexible"]
            assert len(ix) <= 8
            steps = np.repeat(info["scales"].astype(float), 64)[:n]
            low = np.repeat(info["first"].astype(float), 64)[:n] + steps * info["low"] - values

            def objective(e):
                return np.log(p @ np.exp(e)) - p @ e

            best = np.inf
            for mask in itertools.product((0, 1), repeat=len(ix)):
                diff = low.copy()
                diff[ix] += steps[ix] * mask
                best = min(best, objective(diff))
                vertices += 1
            packet, _, _ = encode_grid(info, "exact")
            error = objective(unpack(packet, n) - values) - best
            worst = max(worst, abs(error))
            assert abs(error) < 2e-12
            cases += 1
            tail = encode_tail(p, np.log(p), len(packet))
            q = np.exp(decode_tail(tail, n))
            assert len(tail) == len(packet) and abs(q.sum() - 1) < 2e-6
    return {"cases": cases, "vertices": vertices, "max_absolute_optimum_error_nat": float(worst)}


def replay(summary):
    out = {}
    for model in MANIFESTS:
        grouped = {}
        with gzip.open(ROOT / f"results/encoder/{model}-rows.csv.gz", "rt", encoding="utf8") as stream:
            for row in csv.DictReader(stream):
                grouped.setdefault((row["document"], row["position"]), []).append(row)
        hits = {k: 0 for k in (*RULES, "topk")}
        losses = {k: [] for k in hits}
        costs = {k: [] for k in (*hits, "extended")}
        for rec in grouped.values():
            for rule in hits:
                x = next(r for r in rec if r["width"] == "4" and r["rule"] == rule)
                v = float(x["kl"])
                losses[rule].append(v)
                hits[rule] += int(v <= 0.01)
            for rule in costs:
                feasible = [
                    int(r["nbytes"])
                    for r in rec
                    if float(r["kl"]) <= 0.01
                    and (
                        r["width"] == "0"
                        or r["rule"] == rule
                        or (rule == "extended" and r["rule"] in ("exact", "topk"))
                    )
                ]
                costs[rule].append(min(feasible) * 8 / int(rec[0]["vocab"]))
        published = summary["models"][model]
        assert all(hits[r] == published["widths"]["4"][r]["hits"]["0.01"] for r in hits)
        for rule in hits:
            assert (
                abs(sum(losses[rule]) / len(losses[rule]) - published["widths"]["4"][rule]["kl"]["mean"])
                < 1e-12
            )
        for rule in costs:
            assert (
                abs(
                    sum(costs[rule]) / len(costs[rule])
                    - published["budgets"]["0.01"][rule]["bits"]["mean"]
                )
                < 2e-12
            )
        out[model] = {"primary_rows": len(grouped), "primary_hits_verified": hits}
    return out


def exhaustive_whole():
    from encoder_whole import whole
    from finite_center import divergence

    rng = np.random.default_rng(401208)
    checked = vertices = 0
    worst = 0.0
    for width in (2, 3, 4):
        levels = (1 << width) - 1
        for trial in range(5):
            n = 67
            support = np.array([2, 4, 64, 66])
            p = np.zeros(n)
            p[support] = rng.dirichlet(np.ones(4))
            step = np.repeat([0.5, 1.5], 64)[:n]
            y = rng.uniform(0, levels, n) * step
            y[[0, 64]] = 0
            y[[1, 65]] = levels * step[[1, 65]]
            y = y.astype(np.float32).astype(float)
            info = grid(y, y, p, width)
            packet, _ = whole(info, p, y, lambda p, e, target: (divergence(p, e), 0.0))
            observed = unpack(packet, n) - y
            codes = np.array(list(itertools.product(range(levels + 1), repeat=4)))
            err = codes * step[support] - y[support]
            probs = p[support]
            mean = np.sum(err * probs, axis=1)
            value = np.log(np.sum(probs * np.exp(err - mean[:, None]), axis=1))
            diff = abs(divergence(p, observed) - np.min(value))
            worst = max(worst, diff)
            vertices += len(codes)
            checked += 1
    assert worst < 2e-12
    return dict(
        cases=checked, positive_mass_code_tuples=vertices, max_absolute_optimum_error_nat=float(worst)
    )


def replay_whole(summary):
    report = {}
    for name in MANIFESTS:
        with gzip.open(ROOT / f"results/encoder/{name}-whole.csv.gz", "rt", encoding="utf8") as stream:
            rows = list(csv.DictReader(stream))
        published = summary["models"][name]
        for method in ("nearest", "adjacent", "whole", "topk32", "topk16"):
            values = [float(r[method + "_kl"]) for r in rows]
            cell = published["methods"][method]
            assert sum(x <= 0.01 for x in values) == cell["passes"]["0.01"]
            assert abs(sum(values) / len(rows) - cell["kl"]["mean"]) < 1e-12
            assert max(values) == cell["max_kl"]
        separated = sum(float(r["adjacent_kl"]) - float(r["whole_kl"]) > 1e-10 for r in rows)
        inside = sum(
            int(r["first_adjacent_prefix"]) <= int(r["prefix"]) <= int(r["last_adjacent_prefix"])
            for r in rows
        )
        assert inside == sum(int(r["outside_adjacent"]) == 0 for r in rows)
        assert separated == published["count_separated_above_1e_minus10"]
        report[name] = {
            "rows": len(rows),
            "separated": separated,
            "inside_adjacent_prefix_window": inside,
        }
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", type=Path)
    ap.add_argument("--whole-summary", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = {"exhaustive": exhaustive(), "exhaustive_whole": exhaustive_whole()}
    if args.summary:
        result["independent_replay"] = replay(json.loads(args.summary.read_text(encoding="utf8")))
    if args.whole_summary:
        result["independent_whole_replay"] = replay_whole(
            json.loads(args.whole_summary.read_text(encoding="utf8"))
        )
    if args.out:
        write_json(args.out, result)
    print(json.dumps(result, indent=2))
