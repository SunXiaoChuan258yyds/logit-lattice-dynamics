"""Render transfer tables from the committed finite-population and per-method records."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = (
    ("public", "Top-512"),
    ("compact", "Compact top-$K$"),
    ("iid", "Teacher IDs"),
    ("k3", "Likelihood ratio"),
    ("residual", "Signed correction"),
    ("head_tail", "Head plus sampled tail"),
)
STORAGE = (
    ("dense_individual", "Dense only"),
    ("sparse_k512_all", "All rows, top-512"),
    ("sparse_k1032_all", "All rows, top-1032"),
    ("mixed_individual", "Top-512 + audits"),
)


def read_csv(path):
    with path.open(encoding="utf8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((value.rstrip() + "\n").encode("utf8"))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def render(results, out):
    packet = []
    modes = ("lfm", "lfm-cpu", "qwen")
    for mode in modes:
        folder = results / ("transfer-packets-" + mode)
        data = json.loads((folder / "summary.json").read_bytes())
        strict = json.loads((results / "transfer-numeric" / (mode + ".json")).read_bytes())
        for key, label in METHODS:
            score = data["methods"][key]
            packet.append(dict(panel=mode, method=key, label=label, gap_rmse=score["gap_rmse"],
                               choice_frequency=score["correct_choice_rate"], pairs=data["pairs"],
                               seed0_resolved=strict[key]["determined"] if key in strict else ""))
    write_csv(out / "tables/transfer-packets.csv", packet)
    header = [
        r"\begin{table}[t]\centering\small",
        r"\caption{Gap RMSE at 3,076 bytes per position, in $10^{-6}$ nat/token. The LFM columns share models and articles but use different inference backends. Qwen uses 640 sampled positions. Each entry aggregates all candidate pairs. Randomized packets use 32 seeds.}",
        r"\label{tab:packets}\begin{tabular}{lrrr}\toprule",
        r"Reference & LFM GPU & LFM CPU & Qwen\\\midrule",
    ]
    for key, label in METHODS:
        values = [next(x for x in packet if x["panel"] == mode and x["method"] == key) for mode in modes]
        header.append(label + " & " + " & ".join(f"{x['gap_rmse'] * 1e6:,.1f}" for x in values) + r"\\")
    header.append(r"\bottomrule\end{tabular}\end{table}")
    write_text(out / "paper/packet-results.tex", "\n".join(header))

    design = {r["design"]: r for r in read_csv(results / "reference-storage/budget-designs.csv")}
    ledger = {r["design"]: r for r in read_csv(results / "reference-storage/budget-ledger.csv")}
    rows = []
    for key, label in STORAGE:
        d, cost = design[key], ledger[key]
        rows.append(dict(design=key, label=label, candidates_per_model=int(cost["candidate_positions_per_checkpoint"]),
                         dense_checks=int(cost["dense_rows"]), charged_bytes=int(cost["charged_bytes"]),
                         gap_rmse=float(d["gap_analytic_rmse"]), correct=float(d["p_correct"])))
    write_csv(out / "tables/transfer-storage.csv", rows)
    content = [
        r"\begin{table}[t]\centering\small",
        r"\caption{Reference cap of 127,015,424 bytes on 20,480 Qwen positions. RMSE is exact for the specified design and population ($10^{-6}$ nat/token). Choice is the percentage selecting the dense winner in 10,000 designs, or the deterministic verdict.}",
        r"\label{tab:storage}\begin{tabular}{lrrr}\toprule",
        r"Reference & Dense rows & RMSE & Choice (\%)\\\midrule",
    ]
    for r in rows:
        content.append(f"{r['label']} & {r['dense_checks']} & {r['gap_rmse'] * 1e6:,.1f} & {100*r['correct']:.2f}" + r"\\")
    content.append(r"\bottomrule\end{tabular}\end{table}")
    write_text(out / "paper/population-results.tex", "\n".join(content))
    return packet, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    render(a.results, a.out)
