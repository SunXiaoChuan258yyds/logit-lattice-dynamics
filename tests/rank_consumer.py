"""Consumer checks on constructed inputs. Run directly from the repository root."""
import argparse
import importlib
import math
from pathlib import Path
import sys
import types

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.rank_consumer import _bf16_round, aggregate_scores, cached_kld_rows, encode_teacher


def dense_weights(ids, head, width):
    head_weights = [math.exp(float(v)) for v in head]
    residual = 1 - min(math.fsum(head_weights), math.exp(-1e-7))
    w = np.full(width, residual / (width - len(ids)))
    w[ids] = head_weights
    return w


def dense_score(weights, logits):
    z = [float(v) for v in logits]
    maximum = max(z)
    log_sum = maximum + math.log(math.fsum(math.exp(v - maximum) for v in z))
    return math.fsum(w * (math.log(w) - (v - log_sum)) for w, v in zip(weights, z))


def test_cache():
    inputs = np.array([1 + 1/256, 1 + 3/256, -1 - 1/256, -1 - 3/256], dtype=np.float32)
    np.testing.assert_array_equal(_bf16_round(inputs), [1, 1 + 1/64, -1, -1 - 1/64])
    z = np.array([[1.25, -7, 4, .5, 2]], dtype=np.float32)
    ids, head = encode_teacher(z, 9)
    np.testing.assert_array_equal(ids, [[2, 4, 0, 3]])
    # Independent nearest-BF16 calculation on these normal, non-tied values.
    log_z = math.log(math.fsum(math.exp(float(v)) for v in z[0]))
    expected = []
    for i in ids[0]:
        value = z[0, i].item() - log_z
        step = 2 ** (math.floor(math.log2(abs(value))) - 7)
        expected.append(round(value / step) * step)
    np.testing.assert_array_equal(head, [expected])
    # The first two retained *stored* values tie; FP32 selected their order
    # before the BF16 cast, including at the K=1 boundary.
    close = np.array([-.0001, 0., -1., -2., -3.], dtype=np.float32)
    two_ids, two_head = encode_teacher(close, 2)
    np.testing.assert_array_equal(two_ids, [1, 0])
    assert two_head[0] == two_head[1]
    one_id, _ = encode_teacher(close, 1)
    np.testing.assert_array_equal(one_id, [1])


def test_scores():
    # Below/above half-mass and above unit mass, plus a noncontiguous student's padded ID.
    head = np.array([[-2.0, -2.125], [-1.25, -1.375], [-.69140625, -.69140625]], dtype=np.float32)
    ids = np.array([[2, 4], [3, 0], [1, 4]], dtype=np.int32)
    student = np.array([[.5, 0, -.25, -2, 1, 10], [-1, 4, 2, 1, 1, -4],
                        [3, -2, .75, 1, 0, 12]], dtype=np.float32)
    weights = [dense_weights(i, h, 5) for i, h in zip(ids, head)]
    assert weights[-1].sum() > 1.001
    truth = [dense_score(w, z[:5]) for w, z in zip(weights, student)]
    for dtype, tolerance in [(np.float64, 5e-14), (np.float32, 4e-6)]:
        scores = cached_kld_rows(ids, head, student, 5, dtype=dtype)
        assert scores.dtype == dtype
        np.testing.assert_allclose(scores, truth, rtol=0, atol=tolerance)


def test_shared_floor_reversal():
    p = np.array([.5, .25, .125, .075, .05])
    ids, head = encode_teacher(np.log(p), 1)
    r = dense_weights(ids, head, len(p))
    np.testing.assert_allclose(r.sum(), 1, rtol=0, atol=1e-15)
    candidates = [.95*p + .05*r, .05*p + .95*r]
    full = [dense_score(p, np.log(q)) for q in candidates]
    cached = [aggregate_scores(cached_kld_rows(ids, head, np.log(q), len(p)))["mean"]
              for q in candidates]
    floor = aggregate_scores(cached_kld_rows(ids, head, np.log(p), len(p)))["mean"]
    assert full[0] < full[1] and 0 <= cached[1] < cached[0] < floor


def aggregation_case():
    raw = np.array([[8, -2, 4, np.inf], [77, 3, 2, 90], [1, 6, 1, np.nan]])
    mask = np.array([[1, 1, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1]], dtype=bool)
    return raw, mask, (1, 4)


def test_aggregate():
    raw, mask, window = aggregation_case()
    s = aggregate_scores(raw, mask=mask, score_window=window)
    assert s["tokens_scored"] == 4 and s["tokens_dropped_nonfinite"] == 2
    assert s["mean"] == 3.0
    assert [v["mean"] for v in s["by_sequence"].values()] == [2, 2, 6]
    expected_se = math.sqrt(1.5 * (4 + 1 + 9) / 16)
    assert math.isclose(s["se"], expected_se)
    empty = aggregate_scores(np.array([np.nan, np.inf]))
    assert empty["mean"] is None and empty["tokens_dropped_nonfinite"] == 2


def compare_upstream(source, native):
    # Load the immutable upstream scientific core without importing its model-loading
    # stack. The package path permits its own relative imports during aggregation.
    pkg = types.ModuleType("rank_test_upstream")
    pkg.__path__ = [str(source.resolve() / "src" / "mlx_kld")]
    sys.modules[pkg.__name__] = pkg
    upstream = importlib.import_module(pkg.__name__ + ".kld_math")
    raw, mask, window = aggregation_case()
    ref = upstream.Aggregator()
    positions = np.broadcast_to(np.arange(raw.shape[1]), raw.shape)
    seq = np.broadcast_to(np.arange(raw.shape[0])[:, None], raw.shape)
    select = mask & (window[0] <= positions) & (positions < window[1])
    ref.update(raw[select], mask[select], mask[select], positions[select], seq[select])
    official = ref.finalize()
    s = aggregate_scores(raw, mask=mask, score_window=window)
    for key in ("mean", "se"):
        assert s[key] == official["kld"][key]
    for key in ("tokens_scored", "tokens_dropped_nonfinite"):
        assert s[key] == official[key]
    if native:
        import mlx.core as mx
        rng = np.random.default_rng(121)
        teacher = rng.normal(size=(2, 3, 71)).astype(np.float32)
        student = rng.normal(size=teacher.shape).astype(np.float32)
        ids, head = encode_teacher(teacher, 19)
        z = mx.array(teacher)
        log_p = z - mx.logsumexp(z, axis=-1, keepdims=True)
        idx = mx.argpartition(log_p, kth=-19, axis=-1)[..., -19:]
        vals = mx.take_along_axis(log_p, idx, axis=-1)
        order = mx.argsort(-vals, axis=-1)
        native_ids = mx.take_along_axis(idx, order, axis=-1).astype(mx.int32)
        native_head = mx.take_along_axis(vals, order, axis=-1).astype(mx.bfloat16)
        native_scores, _, _ = upstream.kld_from_topk(native_head, native_ids, mx.array(student), 71)
        np.testing.assert_array_equal(ids, np.asarray(native_ids))
        np.testing.assert_array_equal(head, np.asarray(native_head.astype(mx.float32)))
        np.testing.assert_allclose(cached_kld_rows(ids, head, student, 71),
                                   np.asarray(native_scores), rtol=1e-5, atol=3e-6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-source", type=Path, help="extracted upstream repository 320fd6e3")
    parser.add_argument("--native-mlx", action="store_true", help="also compare the native MLX row kernel")
    args = parser.parse_args()
    if args.native_mlx and args.upstream_source is None:
        parser.error("--native-mlx requires --upstream-source")
    for test in (test_cache, test_scores, test_shared_floor_reversal, test_aggregate):
        test()
    if args.upstream_source:
        compare_upstream(args.upstream_source, args.native_mlx)
    print("rank consumer checks passed")
