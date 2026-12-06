"""Rebuild the conference comparisons and figure from the released trial records."""
import csv
import json
from pathlib import Path

import numpy as np

import gemm_check
import noise_checks
import origin_check
import probe_score
import shared_score
import trajectory_score

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def figure(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#155777", "#ad4a26"]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#252d32"}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(6.85, 2.5), width_ratios=(1.7, 1),
                                          layout="constrained")
        a = [row for row in rows if row["panel"] == "trajectory"]
        x = np.arange(len(a))
        values = np.array([r["value"] for r in a])
        ci = np.array([[r["lower"] for r in a], [r["upper"] for r in a]])
        left.axhline(.1, ls=":", c="#777777", lw=.9, label="0.10 nat threshold")
        left.errorbar(x, values, yerr=[values-ci[0], ci[1]-values], marker="o", ms=4,
                      color=colors[0], lw=1.2, capsize=2, label="Held-out target CE")
        left.plot(x, [r["forecast"] for r in a], marker="s", ms=3.2, lw=1, ls="--",
                  color=colors[1], label="Calibration forward KL")
        left.set(xticks=x, xticklabels=["0", ".512", "4", "16", "32", "64", "96", "143"],
                 ylabel="Excess loss (nats/token)", xlabel="Pythia-70m training step (thousands)")
        left.legend(frameon=False, fontsize=7, loc="upper left")
        left.set_title("A   Terminal BF16 cast", loc="left", fontsize=9, fontweight="bold")
        b = [row for row in rows if row["panel"] == "coupling"]
        for i, row in enumerate(b):
            v = row["value"]*1000
            right.errorbar(i, v, yerr=[[v-row["lower"]*1000], [row["upper"]*1000-v]], fmt="o",
                           color=colors[i], capsize=3, ms=5)
        right.axhline(5, ls=":", color="#777777", lw=.9)
        right.set(xticks=[0,1], xticklabels=["14m","70m"], xlim=(-.55,1.55), ylim=(0,12),
                  ylabel="MAE gain (millinats/token)", xlabel="Pythia checkpoint")
        right.set_title("B   Decoded vs. size-informed", loc="left", fontsize=9, fontweight="bold")
        for ax in (left,right):
            ax.grid(axis="y", alpha=.17)
            ax.set_axisbelow(True)
        fig.savefig(out, dpi=320, metadata={"Software":"conference_results.py"})
        plt.close(fig)


def run(out, same):
    tables, figures = out/"tables", out/"figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    probe = probe_score.score()
    same(probe, read(ROOT/"results/coupling/scores.json"), "phase probes")
    shared = tables/"shared.json"
    shared_score.score(shared)
    same(read(shared), read(ROOT/"results/shared/scores.json"), "shared features")
    binary, _ = noise_checks.binary_comparison()
    binary["context_mae"] = noise_checks.context_comparison()
    noise_checks.check_collision_identity()
    noise_ref = read(ROOT/"results/noise/independent-check.json")
    same(binary, {k:noise_ref[k] for k in binary}, "batch noise")
    gemm_check.check(ROOT/"results/gemm")
    origin_check.check(ROOT/"results/origin")
    trajectory = trajectory_score.summarize()
    same(trajectory, read(ROOT/"results/trajectory/summary.json"), "training checkpoints")
    if trajectory_score.paper(trajectory).strip() != (ROOT/"paper/trajectory-results.tex").read_text(encoding="utf8").strip():
        raise ValueError("The published trajectory table differs from the rebuilt LaTeX.")
    rows = []
    for step in sorted(trajectory["cells"], key=int):
        centers = trajectory["cells"][step]
        mean, lo, hi = centers["raw"]["hard"]
        rows.append(dict(panel="trajectory", setting=step, value=mean, lower=lo, upper=hi,
                         forecast=trajectory["predictions"][step]["kl"]))
    for model, c in probe["models"].items():
        lo, hi = c["advantage_ci"]
        rows.append(dict(panel="coupling", setting=model, value=c["advantage"], lower=lo,
                         upper=hi, forecast=""))
    csv_path = figures/"conference-data.csv"
    with csv_path.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    source = ROOT/"figures/conference-data.csv"
    if source.exists():
        with source.open(encoding="utf8",newline="") as f:
            same(rows,list(csv.DictReader(f)), "conference figure source")
    figure(rows, figures/"conference.png")
    for name, result in (("phase",probe),("trajectory",trajectory),("noise",binary)):
        (tables/f"{name}.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n", encoding="utf8")
    print("Verified scalar probes, shared heads, batch noise, native GEMM, fitted origins and checkpoint trajectory.")
