"""Recompute the paper summaries and main figure from archived numerical data, entirely on CPU."""
import argparse
import csv
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments"))
import score_onset
import score_table
import paper_numbers


SOURCES = ("brown", "movie_reviews")
SEEDS = (17011, 17021, 17027, 17033, 17041, 17047)
STEPS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
ARMS = ("float-0", "shared-0.125", "independent-0.125", "fixed-0.125",
        "shared-12", "independent-12", "fixed-12")
METRICS = ("draw", "mixture", "raw")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def same(a, b, location):
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError(f"Keys differ in {location}")
        for k, v in a.items():
            same(v, b[k], f"{location}/{k}")
    elif isinstance(a, list):
        if len(a) != len(b):
            raise ValueError(f"Length differs in {location}")
        for i, (v, w) in enumerate(zip(a, b)):
            same(v, w, f"{location}/{i}")
    elif isinstance(a, bool) or isinstance(b, bool):
        if a is not b:
            raise ValueError(f"Boolean differs in {location}")
    else:
        try:
            match = math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=2e-10)
        except (ValueError, TypeError):
            match = a == b
        if not match:
            raise ValueError(f"{location}: reproduced {a!r}, archived {b!r}")


def table_regression(out):
    for source in SOURCES:
        score_table.main(source, out / "tables")
        for filename in ("losses.csv", "gaps.csv", "errors.csv", "decision.json"):
            built = out / "tables" / source / filename
            reference = ROOT / "tables" / source / filename
            if built.suffix == ".json":
                same(load_json(built), load_json(reference), filename)
            else:
                with built.open(newline="") as left, reference.open(newline="") as right:
                    same(list(csv.DictReader(left)), list(csv.DictReader(right)), filename)
    onset = out / "tables/onset.json"
    score_onset.main(onset)
    same(load_json(onset), load_json(ROOT / "tables/onset.json"), "onset")


def figure_row(panel, source, setting, metric, x, y, lo=None, hi=None):
    return dict(panel=panel, source=source, setting=setting, metric=metric,
                x=x, mean=y, lower95=lo, upper95=hi)


def transformer_data():
    reference = load_json(ROOT / "results/transformer/summary.json")
    raw_dir = ROOT / "results/transformer"
    if len(list(raw_dir.glob("*.csv.gz"))) != len(SEEDS) * len(ARMS):
        raise ValueError("Expected exactly 42 compressed trajectory files")
    rows, endpoints = [], {}
    for arm in ARMS:
        endpoints[arm] = {}
        raw = {}
        for seed in SEEDS:
            with gzip.open(raw_dir / f"{seed}-{arm}.csv.gz", "rt", encoding="utf-8", newline="") as stream:
                for r in csv.DictReader(stream):
                    if r["split"] != "valid":
                        continue
                    index = (r["source"], r["document"], seed, int(r["step"]))
                    if index in raw:
                        raise ValueError(f"Duplicate document measurement {index}")
                    raw[index] = [float(r[m]) for m in METRICS]
        if len(raw) != 2 * 24 * len(SEEDS) * len(STEPS):
            raise ValueError(f"Incomplete {arm} records")
        domains = []
        for source in SOURCES:
            docs = sorted({d for so, d, _, _ in raw if so == source})
            values = np.array([[[raw[source, doc, s, t] for t in STEPS] for doc in docs] for s in SEEDS])
            if values.shape != (6, 24, 9, 3):
                raise ValueError(f"Unexpected {arm}/{source} dimensions {values.shape}")
            means = values.mean(axis=(0, 1))
            endpoints[arm][source] = {"change_0_32": {}}
            rng = np.random.default_rng(88113)
            si = rng.integers(len(SEEDS), size=(4000, len(SEEDS)))
            di = rng.integers(24, size=(4000, 24))
            for j, m in enumerate(METRICS):
                same(means[:, j].tolist(), reference[arm][source]["valid_mean"][m], f"{arm}/{source}/{m}")
                delta = values[:, :, STEPS.index(32), j] - values[:, :, 0, j]
                draws = delta[si[:, :, None], di[:, None, :]].mean((1, 2))
                endpoint = {"mean": float(delta.mean()), "joint95": np.percentile(draws, [2.5, 97.5]).tolist()}
                for field, value in endpoint.items():
                    same(value, reference[arm][source]["change_0_32"][m][field], f"{arm}/{source}/{m}/{field}")
                endpoints[arm][source]["change_0_32"][m] = endpoint
                for t in (0, 32, 128):
                    rows.append(figure_row("three_times", source, arm, m, t, means[STEPS.index(t), j]))
            domains.append(values)
        if arm not in ("shared-0.125", "shared-12"):
            continue
        # The same six seeds train on both corpora. Each bootstrap draw resamples seeds once,
        # then independently resamples whole documents within the two evaluation domains.
        rng = np.random.default_rng(88309)
        si = rng.integers(6, size=(2000, 6))
        ds = [rng.integers(24, size=(2000, 24)) for _ in domains]
        point = sum(a.mean((0, 1)) for a in domains) / len(domains)
        for j, m in enumerate(METRICS[:2]):
            for ti, t in enumerate(STEPS):
                draws = sum(a[:, :, ti, j][si[:, :, None], di[:, None, :]].mean((1, 2))
                            for a, di in zip(domains, ds)) / len(domains)
                lo, hi = np.percentile(draws, [2.5, 97.5])
                rows.append(figure_row("A" if arm.endswith(".125") else "B", "equal-domain mean",
                                       arm, m, t, point[ti, j], lo, hi))
    return rows, endpoints


def other_panels(out):
    rows = []
    for source in SOURCES:
        with (out / "tables" / source / "errors.csv").open(newline="") as handle:
            data = list(csv.DictReader(handle))
        ids = sorted({r["seed"] for r in data})
        for k, field in enumerate(("rank_clock", "oracle")):
            errors = np.array([np.mean([float(r[field]) for r in data if r["seed"] == s]) for s in ids])
            point = float(errors.mean())
            expected = load_json(out / "tables" / source / "decision.json")["ordered_gaps_mae"][k]
            same(point, expected, f"gap MAE/{source}/{field}")
            indexes = np.random.default_rng(41553).integers(len(ids), size=(2000, len(ids)))
            lo, hi = np.percentile(errors[indexes].mean(1), [2.5, 97.5])
            rows.append(figure_row("C", source, "table language model", field, k, point, lo, hi))
    onset = load_json(out / "tables/onset.json")
    for i, h in enumerate(onset["grid"]):
        rows.append(figure_row("D", "Reuters", "one update", "measured", h, onset["mean"][i],
                               *onset["crossed95"][i]))
        rows.append(figure_row("D", "Reuters", "one update", "forecast", h, onset["scores"]["curve"]["forecast"][i]))
    rows.append(figure_row("D", "Reuters", "one update", "calibration root", onset["calibration_crossover"], 0.))
    return rows


def draw_figure(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    blue, orange, dark, light = "#005B80", "#A74314", "#20282D", "#D7DDE0"
    style = {"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 10.5,
             "axes.labelsize": 8.5, "legend.fontsize": 8, "axes.spines.top": False,
             "axes.spines.right": False, "axes.edgecolor": "#657178", "axes.labelcolor": dark,
             "xtick.color": dark, "ytick.color": dark, "text.color": dark, "figure.facecolor": "white"}
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(7.7, 5.4), layout="constrained")
        fig.get_layout_engine().set(w_pad=.08, h_pad=.08, wspace=.09, hspace=.12)
        for ax in axes.ravel():
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=light, linewidth=.55)
            ax.tick_params(length=3)
        for ax, panel, title in zip(axes[0], ("A", "B"), ("Fine grid, h = 0.125", "Coarse grid, h = 12")):
            ax.set_title(f"{panel}   {title}", loc="left", fontweight="bold")
            for m, name, color, line, marker in (("draw", "Single-draw CE", orange, "-", "o"),
                                                 ("mixture", "CE of mean probability", blue, "--", "^")):
                series = [r for r in rows if r["panel"] == panel and r["metric"] == m]
                x, y, lo, hi = [[r[f] for r in series] for f in ("x", "mean", "lower95", "upper95")]
                ax.fill_between(x, lo, hi, color=color, alpha=.12, linewidth=0)
                ax.plot(x, y, ls=line, marker=marker, markersize=3.7, markerfacecolor="white", markeredgewidth=.8,
                        color=color, linewidth=1.45, label=name)
            ax.set(xlim=(-3, 131), ylim=(1.95, 5.05), xticks=(0, 32, 64, 96, 128),
                   xlabel="Training updates", ylabel="Validation CE (nats/character)")
        axes[0, 0].legend(frameon=False, loc="upper left", handlelength=2.7)
        ax = axes[1, 0]
        ax.set_title("C   Predicting ordered logit gaps", loc="left", fontweight="bold")
        for j, (k, label, color, marker) in enumerate((("rank_clock", "Rank-specific rate", blue, "o"),
                                                       ("oracle", "Best common fraction", orange, "s"))):
            points = [r for r in rows if r["panel"] == "C" and r["metric"] == k]
            ys = np.array([r["mean"] for r in points])
            lo = np.array([r["lower95"] for r in points])
            hi = np.array([r["upper95"] for r in points])
            xs = np.arange(2) + (j - .5) * .18
            ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], linestyle="none", marker=marker, markersize=5.2,
                        color=color, capsize=3, label=label)
        ax.set(xlim=(-.45, 1.45), ylim=(0, .09), xticks=(0, 1), xticklabels=("Brown", "Movie reviews"),
               ylabel="Mean absolute gap error (logits)")
        ax.legend(loc="upper left", frameon=False, handlelength=1)
        ax = axes[1, 1]
        ax.set_title("D   First-update loss on Reuters", loc="left", fontweight="bold")
        forecast = sorted((r for r in rows if r["panel"] == "D" and r["metric"] == "forecast"), key=lambda r: r["x"])
        observed = sorted((r for r in rows if r["panel"] == "D" and r["metric"] == "measured"), key=lambda r: r["x"])
        root = next(r["x"] for r in rows if r["metric"] == "calibration root")
        ax.axhline(0, color="#77868A", linewidth=.7)
        ax.axvline(root, ls=":", lw=1, color="#505B62")
        ax.text(root * 1.07, -.325, f"h* = {root:.2f}", fontsize=8)
        ax.plot([r["x"] for r in forecast], [r["mean"] for r in forecast], color=orange, lw=1.7,
                label="Sealed forecast")
        for j, p in enumerate(observed):
            y = p["mean"]
            ax.errorbar(p["x"], y, yerr=[[y - p["lower95"]], [p["upper95"] - y]], fmt="o", ms=3.8,
                        color=blue, mfc="white" if p["x"] == 1 else blue, capsize=2,
                        label="Held-out measurement" if j == 0 else None)
        ax.set_xscale("log", base=2)
        ax.set(xticks=(1, 2, 4, 8, 16, 32), xlim=(.87, 38), ylim=(-.4, .32),
               xlabel="Grid spacing h (log₂ scale)", ylabel="Change in CE (nats/word)")
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.legend(frameon=False, loc="upper left", handlelength=1.7)
        fig.savefig(out, dpi=320, facecolor="white", transparent=False, metadata={
            "Title": "Rounding-grid training dynamics", "Software": "logit-lattice-dynamics reproduce.py",
            "Description": "A/B: shared-grid transformer validation CE. C: table-LM gap errors. D: Reuters one-update loss. Data: main-data.csv."})
        plt.close(fig)


def run(output, transfer_only=False, market_only=False):
    out = output.resolve()
    protected = [ROOT / x for x in ("forecasts", "results", "tables", "figures", "experiments", "paper", "research", "tests")]
    if out == ROOT or ROOT.is_relative_to(out) or any(out.is_relative_to(p) for p in protected):
        raise ValueError("Choose a separate reproduction directory to preserve the archived inputs.")
    out.mkdir(parents=True, exist_ok=True)
    import market_replay
    market_replay.run(out)
    if market_only:
        return
    if transfer_only:
        import transfer_replay
        transfer_replay.run(out,same)
        return
    table_regression(out)
    rows, endpoints = transformer_data()
    rows.extend(other_panels(out))
    endpoint_path = out / "tables/transformer_endpoints.json"
    endpoint_path.write_text(json.dumps(endpoints, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    with (figures / "main-data.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if (ROOT / "figures/main-data.csv").exists():
        with (figures / "main-data.csv").open(newline="") as a, (ROOT / "figures/main-data.csv").open(newline="") as b:
            same(list(csv.DictReader(a)), list(csv.DictReader(b)), "figure-source")
    draw_figure(rows, figures / "main.png")
    import verify_checkpoint
    verify_checkpoint.main()
    tex = out / "paper/numbers.tex"
    tex.parent.mkdir(exist_ok=True)
    tex.write_bytes(paper_numbers.render(out / "tables", endpoint_path).encode("utf-8"))
    if tex.read_text(encoding="utf-8") != (ROOT / "paper/numbers.tex").read_text(encoding="utf-8"):
        raise ValueError("Recomputed TeX table cells differ from paper/numbers.tex")
    import conference_results
    conference_results.run(out, same)
    import revision_results
    revision_results.run(out, same)
    import strong_results
    strong_results.run(out, same)
    import sparse_tail
    archive = ROOT / "results/sparse-tail"
    rebuilt = sparse_tail.verify_and_summarize(archive)
    same(rebuilt, load_json(archive / "summary.json"), "sparse-tail")
    (out / "tables/sparse-tail.json").write_text(json.dumps(rebuilt, indent=2) + "\n", encoding="utf8")
    import phase_free_summary
    phase_summary = phase_free_summary.summarize()
    same(phase_summary, load_json(ROOT / "results/phase-free/summary.json"), "phase-free")
    (out / "tables/phase-free.json").write_text(json.dumps(phase_summary, indent=2) + "\n", encoding="utf8")
    import rank_summary
    import rank_layers_summary
    import rank_figure
    candidate = rank_summary.summarize(ROOT / "results/candidate-ranking")
    layers, contrasts = rank_layers_summary.summarize(ROOT / "results/layer-selection")
    for name, rebuilt in (("candidate-ranking", candidate), ("layer-selection", layers)):
        same(rebuilt, load_json(ROOT / "results" / name / "summary.json"), name)
        (out / "tables" / (name + ".json")).write_text(json.dumps(rebuilt, indent=2) + "\n", encoding="utf8")
    with (out / "tables/layer-pairs.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(contrasts[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(contrasts)
    with (out / "tables/layer-pairs.csv").open(newline="") as a, (ROOT / "results/layer-selection/pair-summary.csv").open(newline="") as b:
        same(list(csv.DictReader(a)), list(csv.DictReader(b)), "layer-pairs")
    rank_figure.draw(layers, figures / "ranking-decisions.png")
    import transfer_replay
    transfer_replay.run(out, same)
    print("Verified both frozen ranking panels and all 1,305 layer contrasts.")
    print("Verified sparse equal-byte packets and phase-free audit decisions.")
    print("Verified the table-LM and Reuters scores and all 42 transformer trajectories.")
    print(f"Figure and its numerical data: {figures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduced"))
    parser.add_argument("--transfer-only", action="store_true", help="recompute the transfer study and its two main tables")
    parser.add_argument("--market-only", action="store_true", help="rebuild the Qwen and LFM2 market results and verify their case-count certificates")
    args=parser.parse_args()
    run(args.output,args.transfer_only,args.market_only)
