"""Integrate held-out Reuters loss over every rounding interval at the locked widths."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from onset import K, SEEDS, SHA, docs, encode, features, model
from table import ROOT, write_json


def phase_integral(z, labels, h):
    """Return the exact phase-mean per-token change from the tied loss."""
    if not np.isfinite(h) or h <= 0:
        raise ValueError("A positive finite grid spacing is required")
    grid_coordinates = z / h
    floors = np.floor(grid_coordinates)
    fractional_parts = grid_coordinates - floors
    first_crossed = np.argsort(-fractional_parts, axis=1, kind="stable")
    boundaries = 1 - np.take_along_axis(fractional_parts, first_crossed, axis=1)
    masses = np.diff(boundaries, axis=1, prepend=0.0, append=1.0)

    # Crossing i increases the normalizer by exp(base_i) * (exp(h) - 1).
    # All terms use the same shift, also removed from the target below.
    offset = floors.max(axis=1, keepdims=True) * h
    base = h * floors - offset
    initial_log_sum = np.logaddexp.reduce(base, axis=1, keepdims=True)
    log_gain = np.log(np.expm1(h)) if h < 1 else h + np.log1p(-np.exp(-h))
    increments = np.take_along_axis(base, first_crossed, axis=1) + log_gain
    partitions = np.logaddexp.accumulate(np.concatenate((initial_log_sum, increments), axis=1), axis=1)
    target = z[np.arange(len(z)), labels] - offset[:, 0]
    return (masses * partitions).sum(axis=1) - target - np.log(z.shape[1])


def direct_intervals(row, target, h):
    """Evaluate ordinary hard rounding at each distinct interval midpoint."""
    frac = row / h - np.floor(row / h)
    endpoints = np.unique(np.r_[0, 1 - frac, 1])
    mids = (endpoints[:-1] + endpoints[1:]) / 2
    rounded = h * np.floor(row[None, :] / h + mids[:, None])
    losses = np.logaddexp.reduce(rounded, axis=1) - rounded[:, target] - np.log(len(row))
    return np.dot(np.diff(endpoints), losses)


def single_spacing_expression(z, labels, h):
    """Evaluate the earlier extrapolation for error attribution only."""
    ordered = np.sort(z, axis=1)[:, ::-1]
    gaps = -np.diff(ordered, axis=1)
    basis = np.log1p((np.arange(1, z.shape[1]) / z.shape[1]) * np.expm1(h)) / h
    return gaps @ basis - (z[np.arange(len(z)), labels] - ordered[:, -1])


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(archive_path):
    if file_sha(archive_path) != SHA:
        raise ValueError("Reuters archive checksum does not match the registered corpus")
    folder = ROOT / "results/onset"
    lock_path = ROOT / "forecasts/onset.json"
    frozen_path = folder / "measurements.npz"
    lock = json.loads(lock_path.read_text(encoding="utf8"))
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf8"))
    with np.load(frozen_path) as original:
        sampled = original["sampled"]
        previous = original["integrated"]
        lengths = original["length"]
    with zipfile.ZipFile(archive_path) as archive:
        dev = docs(archive, "training", 384)
        test = docs(archive, "test", 160)
    if ([doc for doc, _ in dev[:256]] != lock["train_docs"]
            or [doc for doc, _ in test] != metadata["docs"]):
        raise ValueError("Document identities differ from the locked model or test set")
    counts = collections.Counter(w for _, words in dev[:256] for w in words)
    vocab = {w: i + 1 for i, w in enumerate(sorted(counts, key=lambda w: (-counts[w], w))[:K - 1])}
    train, held = encode(dev[:256], vocab), encode(test, vocab)
    np.testing.assert_array_equal(lengths, [len(t) - 2 for t in held])

    widths = np.asarray(lock["grid"])
    exact = np.empty((len(SEEDS), len(held), len(widths)))
    outside = np.zeros(exact.shape, dtype=np.int32)
    outside_sum = np.zeros(len(widths))
    outside_abs = np.zeros(len(widths))
    outside_max = np.zeros(len(widths))
    exact_outside_sum = np.zeros(len(widths))
    proxy_outside_sum = np.zeros(len(widths))
    midpoint_error = 0.0
    max_inside_error = 0.0
    for s, seed in enumerate(SEEDS):
        embeddings, readout = model(train, seed)
        for j, tokens in enumerate(held):
            logits = features(tokens, embeddings) @ readout.T
            labels = tokens[2:]
            spans = np.ptp(logits, axis=1)
            for k, h in enumerate(widths):
                scores = phase_integral(logits, labels, h)
                exact[s, j, k] = scores.mean()
                proxy = single_spacing_expression(logits, labels, h)
                np.testing.assert_allclose(proxy.mean(), previous[s, j, k], atol=2e-12, rtol=0)
                out = spans > h
                outside[s, j, k] = out.sum()
                delta = scores - proxy
                if np.any(out):
                    outside_sum[k] += delta[out].sum()
                    outside_abs[k] += np.abs(delta[out]).sum()
                    outside_max[k] = max(outside_max[k], np.abs(delta[out]).max())
                    exact_outside_sum[k] += scores[out].sum()
                    proxy_outside_sum[k] += proxy[out].sum()
                if np.any(~out):
                    max_inside_error = max(max_inside_error, np.abs(delta[~out]).max())
                # One literal midpoint check per seed, document, and width.
                row = np.argmax(spans)
                direct = direct_intervals(logits[row], labels[row], h)
                midpoint_error = max(midpoint_error, abs(direct - scores[row]))
    if max(midpoint_error, max_inside_error) > 2e-11:
        raise AssertionError("Phase sweep disagrees with an independent interval check")

    np.savez_compressed(folder / "integral-audit.npz", exact=exact,
                        rows_outside=outside, length=lengths, widths=widths)
    by_seed = lambda x: np.average(x, weights=lengths, axis=1)
    total = int(len(SEEDS) * lengths.sum())
    summary = []
    for k, h in enumerate(widths):
        count = int(outside[:, :, k].sum())
        err = sampled[:, :, k] - exact[:, :, k]
        summary.append(dict(
            h=float(h), seed_token_rows=total, rows_outside=count, fraction_outside=count / total,
            sampled_mean=float(by_seed(sampled[:, :, k]).mean()),
            exact_mean=float(by_seed(exact[:, :, k]).mean()),
            single_spacing_mean=float(by_seed(previous[:, :, k]).mean()),
            exact_minus_single_spacing=float(by_seed(exact[:, :, k] - previous[:, :, k]).mean()),
            sampled_minus_exact=float(by_seed(err).mean()),
            seed_document_mae_sampled_vs_exact=float(by_seed(np.abs(err)).mean()),
            max_abs_seed_mean_sampled_minus_exact=float(np.abs(by_seed(err)).max()),
            outside_exact_mean=float(exact_outside_sum[k] / count) if count else None,
            outside_single_spacing_mean=float(proxy_outside_sum[k] / count) if count else None,
            outside_exact_minus_single_spacing=float(outside_sum[k] / count) if count else None,
            outside_mae=float(outside_abs[k] / count) if count else None,
            outside_max_abs_error=float(outside_max[k]) if count else None))
    write_json(folder / "integral-audit.json", dict(
        numerical_method="Sort phase crossings of all class logits, update log-normalizers, integrate by interval length.",
        unit="nat per held-out target, relative to log(128); pooled means weight targets equally within each seed",
        prediction_sha256=file_sha(lock_path), original_measurements_sha256=file_sha(frozen_path),
        archive_sha256=SHA, midpoint_checks=int(exact.size),
        midpoint_max_abs_error=float(midpoint_error), inside_max_abs_error=float(max_inside_error),
        by_width=summary))
    print(json.dumps(summary[0], ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / ".cache/reuters.zip")
    run(parser.parse_args().archive)
