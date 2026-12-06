"""Portable replay of the mean-KLD ranking in asher/mlx-kld 320fd6e3.

The default follows its operation order and precisions on NumPy. Backend
reductions and boundary ties can differ from native MLX. See docs/RANK_CONSUMER.md.
"""
import math

import numpy as np


def _logsumexp(values):
    maximum = np.max(values, axis=-1, keepdims=True)
    return maximum + np.log(np.exp(values - maximum).sum(axis=-1, keepdims=True))


def _bf16_round(values):
    """Round finite FP32 inputs to BF16 (nearest, ties to even), returned in FP32."""
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    retained_lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7fff) + retained_lsb) & np.uint32(0xffff0000)
    return rounded.view(np.float32)


def encode_teacher(teacher_logits, top_k):
    """Build the cache head: descending FP32 log-softmax IDs, BF16 log-probabilities."""
    logits = np.asarray(teacher_logits, dtype=np.float32)
    if logits.ndim < 1 or logits.shape[-1] < 2 or not np.isfinite(logits).all():
        raise ValueError("teacher logits must be finite and have a vocabulary axis of size >= 2")
    if not isinstance(top_k, (int, np.integer)) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    k = min(top_k, logits.shape[-1] - 1)
    log_p = logits - _logsumexp(logits)
    if not np.isfinite(log_p).all():
        raise ValueError("log-softmax overflowed FP32")
    ids = np.argpartition(log_p, -k, axis=-1)[..., -k:]
    retained = np.take_along_axis(log_p, ids, axis=-1)
    order = np.argsort(-retained, axis=-1)
    ids = np.take_along_axis(ids, order, axis=-1)
    head = _bf16_round(np.take_along_axis(retained, order, axis=-1))
    return ids.astype(np.int32), head


def _dtype(dtype):
    kind = np.dtype(dtype)
    if kind not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("use float32 for the consumer or float64 for numerical diagnostics")
    return kind.type


def cached_kld_rows(indices, head, student_logits, vocab_size, *, dtype=np.float32):
    """Compute raw scores on aligned rows from decoded cache data, before clipping.

    A student with a wider output head is sliced to the teacher vocabulary and
    normalized there. Nonfinite raw scores pass through to aggregate_scores.
    """
    dtype = _dtype(dtype)
    ids = np.asarray(indices)
    log_p = np.asarray(head, dtype=dtype)
    logits = np.asarray(student_logits)
    if ids.ndim < 1 or logits.ndim < 1 or ids.shape != log_p.shape or ids.shape[:-1] != logits.shape[:-1]:
        raise ValueError("cache IDs, head values and student logits must refer to the same rows")
    if not isinstance(vocab_size, (int, np.integer)) or not 0 < ids.shape[-1] < vocab_size <= logits.shape[-1]:
        raise ValueError("require 0 < K < teacher vocab size <= student width")
    if not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0) or np.any(ids >= vocab_size):
        raise ValueError("cache indices must be integer token IDs in the teacher vocabulary")
    # Cached IDs come from the writer's top-K selection and must be distinct.
    width = int(vocab_size)
    tail_size = width - ids.shape[-1]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        student = logits[..., :width].astype(dtype, copy=False)
        log_z = _logsumexp(student)[..., 0]
        head_log_q = np.take_along_axis(student, ids, axis=-1) - log_z[..., None]
        all_log_q_sum = student.sum(axis=-1) - dtype(width) * log_z
        tail_log_q_sum = all_log_q_sum - head_log_q.sum(axis=-1)
        log_mass = np.minimum(_logsumexp(log_p)[..., 0], dtype(-1e-7))
        cutoff = dtype(-math.log(2.0))
        near = np.log(-np.expm1(np.minimum(log_mass, dtype(-1e-30))))
        far = np.log1p(-np.exp(np.minimum(log_mass, cutoff)))
        tail_log_p = np.where(log_mass > cutoff, near, far) - dtype(math.log(tail_size))
        head_score = (np.exp(log_p) * (log_p - head_log_q)).sum(axis=-1)
        tail_score = np.exp(tail_log_p) * (dtype(tail_size) * tail_log_p - tail_log_q_sum)
        return head_score + tail_score


def aggregate_scores(raw, *, mask=None, sequence_ids=None, score_window=None, dtype=np.float32):
    """Apply the attention/window mask, finite filter, rowwise clip, then token mean.

    With a sequence-by-position matrix, sequence IDs default to row numbers.
    For a flat stream pass an ID per token to get sequence summaries and the
    sequence-clustered SE. score_window indexes the final (position) axis.
    """
    dtype = _dtype(dtype)
    values = np.atleast_1d(np.asarray(raw, dtype=dtype))
    include = np.ones(values.shape, dtype=bool) if mask is None else np.array(mask, dtype=bool, copy=True)
    if include.shape != values.shape:
        raise ValueError("mask must have one entry per score")
    if score_window is not None:
        start, end = score_window
        positions = np.arange(values.shape[-1])
        include &= (start <= positions) & (positions < end)
    if sequence_ids is None and values.ndim == 2:
        sequence_ids = np.broadcast_to(np.arange(values.shape[0])[:, None], values.shape)
    if sequence_ids is not None:
        keys = np.asarray(sequence_ids)
        if keys.shape != values.shape:
            raise ValueError("sequence_ids must have one entry per score")
    observed = np.isfinite(values) & include
    good = np.maximum(values[observed], dtype(0))
    result = dict(mean=None, tokens_scored=int(good.size),
                  tokens_dropped_nonfinite=int(include.sum() - good.size),
                  se=None, by_sequence={})
    if not good.size:
        return result
    result["mean"] = float(good.mean())
    if sequence_ids is None:
        if good.size > 1:
            result["se"] = float(good.std(ddof=1) / np.sqrt(good.size))
        return result
    ids, group = np.unique(keys[observed], return_inverse=True)
    precise = good.astype(np.float64)
    counts = np.bincount(group)
    means = np.bincount(group, weights=precise) / counts
    result["by_sequence"] = {
        key.item(): dict(tokens_scored=int(n), mean=float(mean))
        for key, n, mean in zip(ids, counts, means)
    }
    if ids.size > 1:
        sums = np.bincount(group, weights=precise - precise.mean())
        variance = (sums ** 2).sum() / good.size ** 2 * (ids.size / (ids.size - 1))
        result["se"] = float(np.sqrt(variance))
    return result
