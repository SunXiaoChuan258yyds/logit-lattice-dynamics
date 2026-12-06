"""Recompute paired document effects and all registered decisions from numerical readouts."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ("natural", "centered", "padded_zero", "padded_512", "centered_512")
POSITIONS = tuple(range(8, 129, 8))
MARGIN = 0.002


def classify(low, high):
    if low > MARGIN:
        return "positive"
    if high < -MARGIN:
        return "negative"
    if low > -MARGIN and high < MARGIN:
        return "equivalent"
    return "inconclusive"


def interval(values, indices):
    by_doc = values.mean(1)
    low, high = np.quantile(by_doc[indices].mean(1), [.025, .975])
    return dict(mean=float(by_doc.mean()), low=float(low), high=float(high),
                decision=classify(low, high))


def load_matrices(path, provenance):
    if hashlib.sha256(path.read_bytes()).hexdigest() != provenance["observations_sha256"]:
        raise ValueError("Readout checksum mismatch")
    with gzip.open(path, "rt", encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    docs = sorted({r["doc"] for r in rows})
    if len(docs) != 128 or len(rows) != 128 * 16 * 5:
        raise ValueError("Incorrect sample size")
    values = {}
    for setting in SETTINGS:
        block = sorted((r for r in rows if r["setting"] == setting), key=lambda r: (r["doc"], int(r["position"])))
        expected = [(d, p) for d in docs for p in POSITIONS]
        if [(r["doc"], int(r["position"])) for r in block] != expected:
            raise ValueError("Missing, duplicated, or unpaired target rows")
        values[setting] = {k: np.array([float(r[k]) for r in block]).reshape(128, 16)
                           for k, v in block[0].items() if k not in ("doc", "setting", "position") and v != ""}
        if not all(np.isfinite(v).all() for v in values[setting].values()):
            raise ValueError("Non-finite observation")
    return docs, values


def score_model(values, indices, meta):
    result = dict(settings={}, comparisons={}, scale={})
    natural = values["natural"]
    for key in ("mean", "span", "maxabs", "spacing"):
        x = natural[key]
        result["scale"][key] = dict(mean=float(x.mean()), min=float(x.min()), median=float(np.median(x)), max=float(x.max()))
    def effect(setting):
        x = values[setting]
        return x["ce_N"] - x["ce_F"]
    gauge = {}
    for name, x in values.items():
        paths = ("C", "O", "OC", "N") + (("Cmean", "Cmax") if name == "natural" else ())
        effects = {p: dict(ce=interval(x["ce_" + p] - x["ce_F"], indices), kl=interval(x["kl_" + p], indices))
                   for p in paths}
        contrasts = {a + "_minus_" + b: interval(x["ce_" + a] - x["ce_" + b], indices)
                     for a, b in [("O", "F"), ("OC", "O"), ("N", "OC"), ("N", "C")]}
        telescoped = (x["ce_O"]-x["ce_F"]) + (x["ce_OC"]-x["ce_O"]) + (x["ce_N"]-x["ce_OC"])
        if abs(telescoped - effect(name)).max() >= 1.e-12 or min(x["kl_" + p].min() for p in paths) < -1.e-10:
            raise ValueError("Arithmetic decomposition or KL positivity failed")
        result["settings"][name] = dict(effects=effects, contrasts=contrasts, reference_ce=float(x["ce_F"].mean()),
                                         native_oc_unequal=float(x["native_oc_unequal"].mean()))
        if name != "natural":
            gauge[name] = float(abs(x["ce_F"] - natural["ce_F"]).max())
    result["gauge_max_abs_ce_vs_natural"] = gauge
    result["checks_within_preregistered_tolerance"] = {
        **{k: v <= MARGIN for k, v in gauge.items()},
        "ordinary_fp32_vs_isolated": meta["ordinary_vs_isolated_max_abs_ce"] <= MARGIN}
    for a, b in (("natural", "centered"), ("padded_512", "centered_512"), ("padded_512", "padded_zero"),
                 ("padded_zero", "natural"), ("centered_512", "centered")):
        result["comparisons"][a+"_minus_"+b] = interval(effect(a) - effect(b), indices)
    return result


def run(inputs):
    meta = json.loads((inputs / "provenance.json").read_text(encoding="utf8"))
    indices = np.random.default_rng(314159).integers(0, 128, (4000, 128))
    models, panels = {}, []
    for name in ("14m", "70m"):
        detail = meta["model_results"][name]
        docs, values = load_matrices(inputs / (name+".csv.gz"), detail)
        if hashlib.sha256("\n".join(docs).encode()).hexdigest() != meta["selection_sha256"]:
            raise ValueError("Document manifest mismatch")
        panels.append(docs)
        models[name] = score_model(values, indices, detail)
    if panels[0] != panels[1]:
        raise ValueError("Checkpoints differ in document sample")
    small, large = models["14m"], models["70m"]
    def native(model, setting):
        return model["settings"][setting]["effects"]["N"]["ce"]["decision"]
    def improvement(model, pair):
        return model["comparisons"][pair]["decision"] == "positive"
    return dict(models=models, n_documents=128, n_targets_per_doc=16, n_bootstrap=4000, bootstrap_seed=314159,
                practical_margin_nats=MARGIN, gates=dict(
                    two_checkpoint_directional_prediction=native(small,"natural") == "equivalent" and native(large,"natural") == "positive",
                    native_small_equivalent=native(small,"natural") == "equivalent",
                    native_large_positive=native(large,"natural") == "positive",
                    centered_large_equivalent=native(large,"centered") == "equivalent",
                    centered_large_improvement=improvement(large, "natural_minus_centered"),
                    centered_large_joint=native(large,"centered") == "equivalent" and improvement(large, "natural_minus_centered"),
                    stress_small_joint=native(small,"padded_512") == "positive" and improvement(small,"padded_512_minus_centered_512")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=ROOT / "results/gemm")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    output = args.out or (args.input / "summary.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(run(args.input), sort_keys=True, indent=2)+"\n", encoding="utf8")
