"""Retrospective, reference-only two-pivot controls for the Federalist shared-phase panel."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from advice_panel import ROOT, verdict
from cell_readback import SharedPhase
from phase_read import layout
from two_block_lower import MODELS


def pivots(shared, probability):
    """A positive rank denotes an attainable, interior phase boundary."""
    tokens = shared.tokens
    rank = shared.rank
    top = []
    if len(tokens):
        first = int(tokens[np.lexsort((tokens, -probability[tokens]))[0]])
        top = [first]
        others = tokens[rank[tokens] != rank[first]]
        if len(others):
            top.append(int(others[np.lexsort((others, -probability[others]))[0]]))
    thirds = []
    available = np.arange(len(shared.cuts))
    for point in (1 / 3, 2 / 3):
        if not len(available):
            break
        at = available[np.argmin(np.abs(shared.cuts[available] - point))]
        thirds.append(int(shared.tokens[shared.first[at]]))
        available = available[available != at]
    return {"top_probability": top, "phase_thirds": thirds}


def compact_index(shared, low, cells, selected):
    ordered = sorted(selected, key=lambda t: shared.rank[t])
    ranks = [0, *(int(shared.rank[t]) for t in ordered), len(cells)]
    labels = []
    for a, b in zip(ranks, ranks[1:]):
        segment = cells[a:b]
        labels.append(int(segment[0]) if np.all(segment == segment[0]) else 0)
    index = bytearray([160 + labels[0]])
    for i, token in enumerate(ordered, 1):
        if labels[i] != labels[i - 1]:
            index.extend(token.to_bytes(2, "little"))
            index.append(int(low[token]) + 16 * labels[i])
    return bytes(index)


def read_rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(cache, dest, model):
    source = read_rows(dest / f"{model}-records.csv")
    orig = json.loads((dest / f"{model}-indices.json").read_text("utf8"))
    indices = {(r["essay"], r["position"], r["case"]): r for r in orig}
    physical = cache / f"advice-packets-{model}.bin"
    receipt = json.loads((dest / f"{model}-payload.json").read_text("utf8"))
    if hashlib.sha256(physical.read_bytes()).hexdigest() != receipt["sha256"]:
        raise ValueError("Physical stream digest differs from the registered panel")
    configs = {}
    with np.load(cache / f"advice-{model}.npz", allow_pickle=False) as f:
        for row, (z, essay, pos) in enumerate(
            zip(f["scores"], f["article_id"], f["position"], strict=True)
        ):
            p, low, lo, hi, fr = layout(z)
            shared = SharedPhase(p, lo, hi, fr)
            selected = pivots(shared, p)
            for case in ("primary", "tight", "loose", "midrange"):
                key = str(essay), int(pos), case
                cells = verdict(shared.losses, indices[key]["budget"])
                ambiguous = int(np.any(cells != cells[0]))
                for method, tokens in selected.items():
                    index = compact_index(shared, low, cells, tokens)
                    configs[key, method] = (row, len(p), index, ambiguous, tokens)
    jobs, table = [], []
    for r in source:
        key = r["essay"], int(r["position"]), r["case"]
        for method in ("top_probability", "phase_thirds"):
            row, n, index, ambiguous, tokens = configs[key, method]
            start = (4 * row + int(r["rep"])) * ((n + 1) // 2)
            jobs.append(dict(id=len(jobs), start=start, vocabulary=n, index=index.hex()))
            table.append(
                dict(
                    essay=key[0],
                    position=key[1],
                    case=key[2],
                    rep=int(r["rep"]),
                    sha256=r["sha256"],
                    budget=float(r["budget"]),
                    kl=float(r["kl"]),
                    full_label=int(r["full_label"]),
                    method=method,
                    selected_tokens=",".join(map(str, tokens)),
                    ambiguous=ambiguous,
                    index=index.hex(),
                    index_bytes=len(index),
                    exact_label=int(r["verdict"]),
                    exact_cost=int(r["index_bytes"]) + int(r["read_bytes"]),
                )
            )
    with tempfile.TemporaryDirectory() as td:
        j = Path(td) / "jobs.json"
        a = Path(td) / "answers.json"
        j.write_text(json.dumps(jobs), encoding="utf8")
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                str(ROOT / "experiments/advice_reader.py"),
                "--jobs",
                str(j),
                "--output",
                str(a),
                "--payload",
                str(physical.resolve()),
            ],
            check=True,
        )
        answers = json.loads(a.read_text("utf8"))
    for i, (r, a) in enumerate(zip(table, answers, strict=True)):
        blocks = a["blocks"]
        if i != a["id"] or len(blocks) > 2 or r["index_bytes"] > 7:
            raise ValueError("Compact reader exceeded its physical budget")
        label = a["verdict"]
        if label and label != r["full_label"]:
            raise ValueError("Unsafe verdict")
        r.update(
            verdict=label,
            reads=len(blocks),
            groups=",".join(str(g) for g, _ in blocks),
            read_bytes=sum(v for _, v in blocks),
            bytes=r["index_bytes"] + sum(v for _, v in blocks),
        )
    write_rows(dest / f"simple-{model}.csv", table)
    return table


def aggregate(rows):
    """All comparisons retain all positions and phases of each resampled essay."""
    output = {}
    rng = np.random.default_rng(917301)
    draws = rng.integers(48, size=(4000, 48))
    for case in ("primary", "tight", "loose", "midrange"):
        output[case] = {}
        for method in ("top_probability", "phase_thirds"):
            s = sorted(
                (r for r in rows if r["case"] == case and r["method"] == method),
                key=lambda r: (r["essay"], r["position"], r["rep"]),
            )
            if len(s) != 384 or len(set(r["essay"] for r in s)) != 48:
                raise ValueError("Invalid paired panel")

            def col(k):
                return np.array([r[k] for r in s]).reshape(48, 8)

            group = {}
            for name, mask in (
                ("all", np.ones((48, 8), dtype=bool)),
                ("ambiguous", col("ambiguous").astype(bool)),
            ):
                denom = mask.sum(axis=1)
                fields = dict(
                    decided=col("verdict") != 0,
                    coverage_gap=(col("exact_label") != 0).astype(int) - (col("verdict") != 0),
                    index_bytes=col("index_bytes"),
                    read_bytes=col("read_bytes"),
                    reads=col("reads"),
                    total_bytes=col("bytes"),
                    excess_bytes=col("bytes") - col("exact_cost"),
                )
                group[name] = dict(
                    n=int(mask.sum()),
                    wrong=int(
                        ((col("verdict") != col("full_label")) & (col("verdict") != 0) & mask).sum()
                    ),
                    decided=int(((col("verdict") != 0) & mask).sum()),
                    estimates={},
                )
                if not denom.sum():
                    continue
                d = denom[draws].sum(axis=1)
                for metric, val in fields.items():
                    a = (val * mask).sum(axis=1)
                    sample = a[draws].sum(axis=1)[d > 0] / d[d > 0]
                    group[name]["estimates"][metric] = dict(
                        mean=float(a.sum() / denom.sum()),
                        ci95=np.quantile(sample, [0.025, 0.975]).tolist(),
                    )
            output[case][method] = group
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=ROOT / "build/strong-cache")
    ap.add_argument("--dest", type=Path, default=ROOT / "results/advice")
    args = ap.parse_args()
    out = {}
    for model in MODELS:
        out[model] = aggregate(run(args.cache, args.dest, model))
        print(
            model,
            [
                (m, x["all"]["decided"], x["ambiguous"]["decided"])
                for m, x in out[model]["primary"].items()
            ],
            flush=True,
        )
    report = dict(
        unit="essay", bootstrap_draws=4000, bootstrap_seed=917301, retrospective=True, models=out
    )
    (args.dest / "simple-summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", "utf8"
    )


if __name__ == "__main__":
    main()
