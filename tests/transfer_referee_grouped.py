"""Referee-originated comparison of two readers of identical top-512 BF16 heads.

Reconstruct the 31 SmolLM native arrays, check every digest, and score the
held-fixed WikiText grid. Only the known shared head projection and the pinned
top-K encoder are imported. Both comparison readers are implemented here.
"""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from rank_consumer import encode_teacher
from rank_hidden_control import Projection
from rank_layer_collect import replay


K = 512
MATERIAL = 0.0001
METHODS = ("dense", "uniform", "grouped")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for piece in iter(lambda: stream.read(1 << 20), b""):
            h.update(piece)
    return h.hexdigest()


def csv_write(path, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def log_probs(z):
    centered = z.astype(np.float64) - z.max(axis=-1, keepdims=True)
    return centered - np.log(np.exp(centered).sum(axis=-1, keepdims=True))


def run(cache, release, out):
    cache, release = cache.resolve(), release.resolve()
    m = json.loads((release / "manifest.json").read_bytes())
    panel = json.loads((release / "panel.json").read_bytes())
    if len(panel) != 236 or len({r["doc"] for r in panel}) != 59:
        raise ValueError("Expected 236 positions and 59 source articles")
    head = m["teacher_head"]
    source = cache / head["file"]
    if digest(source) != m["weight_sha256"]:
        raise ValueError("Teacher GGUF hash mismatch")
    kernel = Projection(cache / "llama-bin", source, head)
    streams = []
    def get(name):
        entry = m["variants"][name]
        path = release / entry["file"]
        hidden_digest = digest(path)
        if hidden_digest != entry["hidden_sha256"]:
            raise ValueError(f"Hidden bytes differ for {name}")
        z = replay(kernel, np.load(path, allow_pickle=False))
        native_digest = hashlib.sha256(memoryview(np.ascontiguousarray(z)).cast("B")).hexdigest()
        if native_digest != entry["native_sha256"]:
            raise ValueError(f"Native replay differs for {name}")
        streams.append(dict(model=name, hidden_path=entry["file"], hidden_sha256=hidden_digest,
                            native_sha256=native_digest))
        return z

    try:
        teacher = get("teacher")
        lp = log_probs(teacher)
        p = np.exp(lp)
        ids, log_head = encode_teacher(teacher, K)
        raw_head = np.exp(log_head.astype(np.float64))
        raw_tail = np.maximum(1 - raw_head.sum(axis=1), -np.expm1(-1e-7))
        total = raw_head.sum(axis=1) + raw_tail
        a, t = raw_head / total[:, None], raw_tail / total
        row = np.arange(len(teacher))[:, None]
        dense_entropy_term = (p * lp).sum(axis=1)
        grouped_entropy_term = (a * np.log(a)).sum(axis=1) + t * np.log(t)
        uniform_entropy_term = grouped_entropy_term - t * np.log(teacher.shape[1] - K)
        risks = []
        for layer in range(30):
            q = log_probs(get(f"layer{layer:02d}"))
            dense = dense_entropy_term - (p * q).sum(axis=1)
            head_ce = -(a * q[row, ids]).sum(axis=1)
            tail_q = np.exp(q)
            tail_q[row, ids] = 0
            grouped = grouped_entropy_term + head_ce - t * np.log(tail_q.sum(axis=1))
            q[row, ids] = 0
            uniform = uniform_entropy_term + head_ce - t * q.sum(axis=1) / (q.shape[1] - K)
            risks.append(np.stack((dense, uniform, grouped), axis=1))
    finally:
        kernel.close()

    with (release / "measurements.csv").open(newline="", encoding="utf8") as fp:
        original = {(int(r["layer"]), r["doc"], int(r["position"])): float(r["true_kl"])
                    for r in csv.DictReader(fp)}
    scores = np.asarray(risks)
    if len(original) != 30 * len(panel):
        raise ValueError("Unexpected number of original dense scores")
    discrepancy = max(abs(scores[k, j, 0] - original[k, p["doc"], int(p["position"])])
                      for k in range(30) for j, p in enumerate(panel))
    if discrepancy > 2e-13:
        raise ArithmeticError("Independent dense KL differs from frozen rows")
    means = scores.mean(axis=1)
    docs = np.array([p["doc"] for p in panel])
    doc_rows = []
    for doc in sorted(set(docs)):
        mask = docs == doc
        if mask.sum() != 4:
            raise ValueError("Unexpected number of article positions")
        for k, values in enumerate(scores[:, mask].mean(axis=1)):
            doc_rows.append(dict(doc=doc, layer=k, positions=4, **dict(zip(METHODS, values))))
    pair_rows = []
    for i, j in itertools.combinations(range(len(means)), 2):
        dense, uniform, grouped = means[i] - means[j]
        pair_rows.append(dict(first=i, second=j, dense=dense, uniform=uniform, grouped=grouped,
                              uniform_reversal=int(dense * uniform < 0),
                              grouped_reversal=int(dense * grouped < 0),
                              dense_material=int(abs(dense) >= MATERIAL)))
    out.mkdir(parents=True, exist_ok=True)
    csv_write(out / "documents.csv", doc_rows)
    csv_write(out / "pairs.csv", pair_rows)
    csv_write(out / "models.csv", [dict(layer=k, **dict(zip(METHODS, x))) for k, x in enumerate(means)])
    summary = {}
    for s, name in enumerate(METHODS):
        winner = int(np.argmin(means[:, s]))
        err = np.array([r[name] - r["dense"] for r in pair_rows])
        reversed_pairs = [r for r in pair_rows if r[name] * r["dense"] < 0]
        summary[name] = dict(winner=winner, true_rank=int((means[:, 0] < means[winner, 0]).sum() + 1),
                             regret=float(means[winner, 0] - means[:, 0].min()),
                             reversals=len(reversed_pairs),
                             material_reversals=sum(r["dense_material"] for r in reversed_pairs),
                             pair_gap_rmse=float(np.sqrt((err**2).mean())))
    report = dict(
        origin="Retrospective independent-referee control proposed after seeing the primary SmolLM outcomes.",
        target="Fixed finite native KL ranking on the 30-candidate SmolLM WikiText grid.",
        interface="Both readers use the same 512 IDs and BF16 log probabilities, common guard, normalization and FP64 scoring. Candidate probabilities are available for every token.",
        scoring="uniform spreads normalized omitted mass equally; grouped scores a single event with candidate mass equal to the sum over omitted tokens.",
        predecessor="https://github.com/sammcj/mlx-kld/blob/3b84048a8f1b73c00e2de073127d4229c42ffa9f/mlx_kld/metrics.py#L465-L483",
        implementation="This applies the grouping principle with the frozen BF16 writer. It does not run the other project's FP32 writer or reproduce Apple's exact floating kernel.",
        rows=len(panel), articles=len(set(docs)), candidates=len(means), pairs=len(pair_rows),
        K=K, material_threshold=MATERIAL, max_dense_row_disagreement=float(discrepancy),
        teacher_gguf_sha256=m["weight_sha256"], input_manifest_sha256=digest(release / "manifest.json"),
        panel_sha256=digest(release / "panel.json"), script_sha256=digest(Path(__file__)),
        numpy=np.__version__, streams=streams, summary=summary,
        files={f: digest(out / f) for f in ("documents.csv", "pairs.csv", "models.csv")},
    )
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))


def old_transfers(out):
    """Counterchecks on the three already-observed transfer archives."""
    from transfer_packets import rows_lfm, rows_qwen

    panels = (("qwen", "qwen-public-transfer", rows_qwen),
              ("lfm", "lfm-transfer", rows_lfm), ("lfm-cpu", "lfm-transfer-cpu", rows_lfm))
    results = []
    for panel, raw_location, read in panels:
        folder = ROOT / "results" / ("transfer-packets-" + panel)
        with np.load(folder / "scores.npz") as original:
            reference = original["truth"][:, 0]
        arrays = []
        for _, z, candidates, _ in read(ROOT / "build" / raw_location):
            ids, h = encode_teacher(z, K)
            a = np.exp(h.astype(np.float64))
            t = max(1 - a.sum(), -np.expm1(-1e-7))
            total = a.sum() + t
            a, t = a / total, t / total
            lp = log_probs(z)
            q = log_probs(candidates)
            full = (np.exp(lp) * (lp - q)).sum(axis=1)
            head = (a * (np.log(a) - q[:, ids])).sum(axis=1)
            prob = np.exp(q)
            prob[:, ids] = 0
            grouped = head + t * (np.log(t) - np.log(prob.sum(axis=1)))
            q[:, ids] = 0
            uniform = head + t * (np.log(t / (len(z) - K)) - q.sum(axis=1) / (len(z) - K))
            arrays.append(np.stack((full, uniform, grouped), axis=1))
        risks = np.asarray(arrays)
        mismatch = float(np.max(abs(reference - risks[:, :, 0])))
        if mismatch > 2e-13 or not np.all(np.isfinite(risks)):
            raise ArithmeticError(f"Reference mismatch on {panel}")
        means = risks.mean(axis=0)
        i, j = np.triu_indices(len(means), 1)
        gaps = means[i] - means[j]
        for m, method in enumerate(METHODS):
            winner = int(means[:, m].argmin())
            changes = gaps[:, m] * gaps[:, 0] < 0
            results.append(dict(panel=panel, method=method, rows=len(risks), comparisons=len(i),
                                winner=winner, regret=float(means[winner, 0] - min(means[:, 0])),
                                reversals=int(changes.sum()),
                                material_reversals=int((changes & (abs(gaps[:, 0]) >= MATERIAL)).sum()),
                                gap_rmse=float(np.sqrt(np.mean((gaps[:, m] - gaps[:, 0])**2))),
                                max_dense_row_disagreement=mismatch,
                                input_score_sha256=digest(folder / "scores.npz")))
    out.mkdir(parents=True, exist_ok=True)
    csv_write(out / "old-transfer.csv", results)
    print("Verified previously observed Qwen, LFM Vulkan and LFM CPU rows.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=ROOT / "build/native-ranking")
    cli.add_argument("--release", type=Path, default=ROOT / "results/layer-selection")
    cli.add_argument("--out", type=Path, default=ROOT / "results/reviewer-grouped-smol")
    cli.add_argument("--old-transfer", action="store_true", help="Score the previously observed transfer panels only")
    args = cli.parse_args()
    if args.old_transfer:
        old_transfers(args.out)
    else:
        run(args.cache, args.release, args.out)
