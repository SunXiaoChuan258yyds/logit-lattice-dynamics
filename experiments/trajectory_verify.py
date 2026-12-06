"""Independently reconstruct the Pythia trajectory results from the two row archives."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
STEPS = (0, 512, 4000, 16000, 32000, 64000, 96000, 143000)
CENTERS = ("raw", "weighted", "max", "mean")
POSITIONS = tuple(range(8, 65, 8))
FIELDS = ("kl", "hard", "certificate", "fisher", "binade", "box_quadratic")
PREDICTORS = ("zero", "kl", "labeled", "fisher", "binade")
PROTOCOL_LOCK = "f6ab29f378006411728e8191671c20d4bcddd7ba"
FORECAST_LOCK = "b52e6bb54a1183ad21831e006bd0be452109f8c7"


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def load_rows(folder, document_count):
    manifest = read_json(folder / "manifest.json")
    archive = folder / "rows.csv.gz"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == manifest["rows_sha256"]
    documents = manifest["documents"]
    assert len(set(documents)) == document_count and documents == sorted(documents)
    assert tuple(manifest["positions"]) == POSITIONS
    document_index = {name: i for i, name in enumerate(documents)}
    values = np.full((len(STEPS), document_count, len(POSITIONS), len(CENTERS), len(FIELDS)), np.nan)
    hashes = {}
    with gzip.open(archive, "rt", encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (STEPS.index(int(row["step"])), document_index[row["doc"]], POSITIONS.index(int(row["position"])))
            cell = (*key, CENTERS.index(row["center"]))
            assert np.isnan(values[cell]).all(), "Duplicate row for one centering rule"
            values[cell] = [float(row[field]) for field in FIELDS]
            assert hashes.setdefault(key, row["row_sha"]) == row["row_sha"]
            assert len(bytes.fromhex(row["row_sha"])) == 32
    assert np.isfinite(values).all()
    assert len(hashes) == len(STEPS) * document_count * len(POSITIONS)
    kl = values[..., FIELDS.index("kl")]
    assert np.all(kl >= -1e-10) and np.all(kl <= values[..., FIELDS.index("certificate")] + 1e-10)
    quadratic = values[..., FIELDS.index("box_quadratic")]
    weighted = quadratic[..., CENTERS.index("weighted")]
    assert np.all(weighted[..., None] <= quadratic + 1e-10)
    return manifest, values


def bootstrap_counts():
    rng = np.random.Generator(np.random.PCG64(652741))
    weights = np.zeros((4000, 64))
    for sample in weights:
        sample[:] = np.bincount(rng.integers(0, 64, 64), minlength=64) / 64.
    return weights


def summarize_documents(per_document, weights, alpha=.05):
    sorted_samples = np.sort(weights @ per_document)
    ranks = np.array([alpha / 2, 1 - alpha / 2]) * (len(sorted_samples) - 1)
    limits = np.interp(ranks, np.arange(len(sorted_samples)), sorted_samples)
    return [float(per_document.mean()), *limits]


def main():
    forecast = ROOT / "forecasts/trajectory"
    validation = ROOT / "results/trajectory"
    calibration_manifest, calibration = load_rows(forecast, 32)
    validation_manifest, held_out = load_rows(validation, 64)
    assert calibration_manifest["sources"] == validation_manifest["sources"]
    assert set(calibration_manifest["documents"]).isdisjoint(validation_manifest["documents"])
    assert calibration_manifest["documents"][-1] < validation_manifest["documents"][0]
    assert calibration_manifest["protocol_lock"] == validation_manifest["protocol_lock"] == PROTOCOL_LOCK
    assert calibration_manifest["forecast_lock"] is None and validation_manifest["forecast_lock"] == FORECAST_LOCK
    report = read_json(validation / "summary.json")
    predictions = read_json(forecast / "predictions.json")
    differences = []

    def check(actual, expected):
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-11)
        differences.append(float(np.max(np.abs(np.asarray(actual) - np.asarray(expected)))))

    weights = bootstrap_counts()
    raw_center = CENTERS.index("raw")
    hard_field = FIELDS.index("hard")
    kl_field = FIELDS.index("kl")
    target_by_document = held_out[:, :, :, raw_center, hard_field].mean(axis=2)
    forecast_matrix = []
    for index, step in enumerate(STEPS):
        key = str(step)
        raw_calibration = calibration[index, :, :, raw_center].mean(axis=(0, 1))
        forecast_values = [0., *(raw_calibration[FIELDS.index(field)] for field in ("kl", "hard", "fisher", "binade"))]
        forecast_matrix.append(forecast_values)
        for predictor, value in zip(PREDICTORS, forecast_values):
            check(value, predictions[key][predictor])
            check(value, report["predictions"][key][predictor])
        for center_index, name in enumerate(CENTERS):
            cell = report["cells"][key][name]
            data = held_out[index, :, :, center_index]
            kl = data[..., kl_field]
            bounds = data[..., FIELDS.index("certificate")]
            check(summarize_documents(data[..., hard_field].mean(axis=1), weights), cell["hard"])
            check(summarize_documents(kl.mean(axis=1), weights), cell["kl"])
            check(bounds.mean(), cell["U"])
            check(np.max(kl - bounds), cell["max_kl_minus_U"])
            assert np.count_nonzero(bounds <= .002) == cell["certified_rows"]
        if index:
            delta = target_by_document[index] - target_by_document[index - 1]
            adjacent = report["adjacent_raw_hard"][key]
            check(summarize_documents(delta, weights), adjacent["pointwise"])
            check(summarize_documents(delta, weights, .05 / 7), adjacent["bonferroni"])

    forecast_matrix = np.array(forecast_matrix)
    errors = np.abs(target_by_document.mean(axis=1)[:, None] - forecast_matrix)
    for index, name in enumerate(PREDICTORS):
        check(errors[:, index], report["stepwise_absolute_errors"][name])
        check(errors[:, index].mean(), report["mae"][name])
        first = next((s for s, v in zip(STEPS, forecast_matrix[:, index]) if v > .10), None)
        assert report["predicted_first_above"][name] == first

    raw = [summarize_documents(row, weights) for row in target_by_document]
    first_point = next((s for s, (v, _, _) in zip(STEPS, raw) if v > .10), None)
    first_lower = next((s for s, (_, low, _) in zip(STEPS, raw) if low > .10), None)
    first_crossing = first_lower
    if first_lower is not None and any(high >= .10 for s, (_, _, high) in zip(STEPS, raw) if s < first_lower):
        first_crossing = None
    assert report["first_point_above"] == first_point
    assert report["first_lower_above"] == first_lower
    assert report["first_confirmed_grid_crossing"] == first_crossing
    print("Verified both archives, 24,576 row-center records, all 40 forecasts, 32 cells and seven adjacent contrasts.")
    print("Largest absolute discrepancy:", format(max(differences), ".3g"))


if __name__ == "__main__":
    main()
