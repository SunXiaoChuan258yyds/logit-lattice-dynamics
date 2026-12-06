# Ranking quantized checkpoints with a cached teacher

## Published use

Asher Feldman's `mlx-kld` v0.1.1 scores next-token distributions from several checkpoints on one token stream and sorts candidates by their mean divergence in nats per scored position. The repository contains a July 2026 comparison with 26 machine-readable records from six publishers, including the BF16 teacher self-comparison and 25 candidate rows. It compares MLX and GGUF quantizations of Qwen3.6-27B on 512 Wikitext-103 sequences of length 512, positions 256 through 511, seed 123, $K=32768$, token-stream hash `3862684d4e318b3b`. The authors use this table to compare quality at similar bits per weight. The published rows establish actual use of the ranking. Establishing an error in any particular ordering would require the corresponding full-teacher and student predictions. [Published table and record list](https://github.com/asher/mlx-kld/blob/320fd6e3c6cb6e5ec4218021a1a7124f68d9f9a2/examples/qwen3.6-27b/comparison.md#L3-L67) · [Authors' comparison](https://github.com/asher/mlx-kld/blob/320fd6e3c6cb6e5ec4218021a1a7124f68d9f9a2/examples/qwen3.6-27b/README.md#L13-L36)

The readme says “Ranking floor-limited siblings against each other is still sound, because they share the same floor.” The same assurance appears in the generated benchmark. The code flags a positive floor only when the mean is strictly below twice that floor. Its comment cites agreement with some published llama.cpp figures down to approximately 2.9 times the floor. The public table marks only the self-comparison with the floor flag. The two GitHub issues/PRs returned by the public API were a dependency change and a release. The benchmark provides the use case; the cited comparisons do not establish a guarantee for close pairs. [Readme](https://github.com/asher/mlx-kld/blob/320fd6e3c6cb6e5ec4218021a1a7124f68d9f9a2/README.md#L212-L221) · [Flag and rationale](https://github.com/asher/mlx-kld/blob/320fd6e3c6cb6e5ec4218021a1a7124f68d9f9a2/src/mlx_kld/report.py#L91-L110) · [Published flag](https://github.com/asher/mlx-kld/blob/320fd6e3c6cb6e5ec4218021a1a7124f68d9f9a2/examples/qwen3.6-27b/comparison.md#L10-L39) · [Dependency PR](https://github.com/asher/mlx-kld/pull/1) · [Release PR](https://github.com/asher/mlx-kld/pull/2)

The 26 published JSON records identify scorer v0.1.0 and each reports 131,072 scored positions. Across v0.1.0 and the pinned v0.1.1, the row scorer, aggregator, student pass and report files have identical blobs. The changes to the cache and comparison modules concern UTC timestamp handling. [Release comparison](https://github.com/asher/mlx-kld/compare/v0.1.0...v0.1.1)

## What the scorer reads

1. Each teacher row is converted to FP32, and log-softmax is computed over its full measured vocabulary of size $V$. The writer selects the largest $K$ log-probabilities **before** rounding, sorts the selected entries by decreasing FP32 value, writes integer token IDs and casts those log-probabilities to BF16. It caps $K$ at $V-1$. Each shard also contains the token IDs, attention mask and a per-row FP32 self-score computed by running the same kernel with the teacher logits as student. Published result JSON contains summary statistics; the teacher cache itself exposes these per-row fields. [Writer](https://github.com/asher/mlx-kld/blob/320fd6e3c6cb6e5ec4218021a1a7124f68d9f9a2/src/mlx_kld/cache.py#L471-L508)
2. A wider student head is sliced to the teacher width before normalization. A narrower head is rejected. For the retained set $S$, write $h_i$ for its BF16 log-probabilities widened to FP32, and $H=\sum_{i\in S}\exp(h_i)$. The real-arithmetic form of the weights is

   $$
   w_i=\begin{cases}
       \exp(h_i),&i\in S,\\
       \bigl(1-\min\{H,\exp(-10^{-7})\}\bigr)/(V-K),&i\notin S .
   \end{cases}
   $$

   The code computes the residual in log space. It clamps `logsumexp(h)` from above at `float32(-1e-7)` (the displayed threshold denotes this stored constant), uses `log1p` or `expm1` on opposite sides of `-log(2)`, and subtracts `log(V-K)`. It retains the head weights even when rounding has made their sum exceed one. The raw score is $s(w,q)=\sum_i w_i(\ln w_i-\ln q_i)$, where $q$ is the full student softmax on the aligned vocabulary. The tail cross-entropy uses the **sum of the individual student log-probabilities** outside $S$. The kernel evaluates this sum by subtracting the gathered head sum from the sum over the full vocabulary. [Vocabulary alignment](https://github.com/asher/mlx-kld/blob/320fd6e3c6cb6e5ec4218021a1a7124f68d9f9a2/src/mlx_kld/scoring.py#L19-L59) · [FP32 kernel](https://github.com/asher/mlx-kld/blob/320fd6e3c6cb6e5ec4218021a1a7124f68d9f9a2/src/mlx_kld/kld_math.py#L56-L107) · [Stable residual](https://github.com/asher/mlx-kld/blob/320fd6e3c6cb6e5ec4218021a1a7124f68d9f9a2/src/mlx_kld/kld_math.py#L14-L28)
3. The scorer intersects the attention mask with the half-open position window, filters and counts nonfinite KLDs, clips each retained FP32 score to a minimum of zero, then averages the individual positions in FP32. The final valid position is included even without a next-token label. Sequence IDs are used for a clustered standard error. A mean of document means matches the token mean only under appropriate weights. A comparison against a common full-teacher target also needs the same finite positions for both candidates. The floor summary independently removes nonfinite floor values and clips negative ones. [Mask and IDs](https://github.com/asher/mlx-kld/blob/320fd6e3c6cb6e5ec4218021a1a7124f68d9f9a2/src/mlx_kld/scoring.py#L145-L187) · [Final aggregation](https://github.com/asher/mlx-kld/blob/320fd6e3c6cb6e5ec4218021a1a7124f68d9f9a2/src/mlx_kld/kld_math.py#L295-L355)
4. The comparison command sorts each teacher's records by the numeric mean. The comparison specification includes the corpus, sequence count and length, seed, $K$, scoring window and token-stream hash. If a teacher table mixes specifications the implementation still sorts its rows, labels the different specifications, and prints a comparability warning. [Comparison keys](https://github.com/asher/mlx-kld/blob/320fd6e3c6cb6e5ec4218021a1a7124f68d9f9a2/src/mlx_kld/compare.py#L26-L49) · [Sorting and mixed-specification notice](https://github.com/asher/mlx-kld/blob/320fd6e3c6cb6e5ec4218021a1a7124f68d9f9a2/src/mlx_kld/compare.py#L189-L212)

## What a shared self-score implies

Write $M=\sum_i w_i=1+\max\{H-\exp(-10^{-7}),0\}\ge1$ and $r=w/M$. In real arithmetic, $s(w,q)=M[D(r\Vert q)+\ln M]\ge0$. For $d_i=\ln q_{B,i}-\ln q_{A,i}$, the cached raw gap equals $\sum_i w_i d_i$, and the desired full-teacher gap is $\sum_i p_i d_i$. Their difference depends on the vector $d$ for the candidate pair. A scalar self-score shared by every student cannot by itself determine the sign.

For a concrete example, take $p=(0.5,0.25,0.125,0.075,0.05)$ and $K=1$. The rounded head leaves $M=1$, and the four reconstructed tail probabilities are equal. Take $q_t=(1-t)p+tr$, $0<t<1$. The derivative of $D(p\Vert q_t)$ is $t\sum_i (r_i-p_i)^2/q_{t,i}>0$. The derivative of $D(r\Vert q_t)$ is $-(1-t)\sum_i (r_i-p_i)^2/q_{t,i}<0$. Thus $t=0.05$ and $t=0.95$ have opposite strict orders under the two scores. Both reconstructed scores are below the common self-score. This constructed pair tests the inference about a shared floor. The frequency of reversals in checkpoint benchmarks requires separate measurements.

The actual cache provides more information than the shared scalar assurance suggests. If $F=s(w,p)$ is the exact row self-score, then $D(r\Vert p)=F/M-\ln M$. Pinsker's inequality gives the same-permission baseline

$$
\left|\sum_i(p_i-r_i)d_i\right|
\le \bigl(\max_i d_i-\min_i d_i\bigr)\sqrt{\tfrac12(F/M-\ln M)}.
$$

This bounds the true gap around the **normalized** reconstructed gap. The raw consumer gap is $M\sum_i r_i d_i$, so mass corrections must be made per position before averaging. The stored `floor_kld` is an FP32 kernel output. A deterministic mathematical certificate using it needs a conservative allowance for the stored value's numerical error. Plain FP64 re-evaluation diagnoses sensitivity but supplies no outward error bound.

## Nearby implementations and evidence

- llama.cpp's published Llama 3 8B scoreboard also orders weight quantizations by KL relative to FP16 and includes a nonzero teacher self-score. Its cache scales and rounds dense values to unsigned 16-bit integers. This is independent evidence for the checkpoint selection task. Its encoding and numeric scale differ from those of Asher's writer. [llama.cpp scoreboard](https://github.com/ggml-org/llama.cpp/blob/92f7da00b49ad814b95832dd6610a825bbdd3033/tools/perplexity/README.md#L34-L55)
- A separate project, `sammcj/mlx-kld`, also studies whether top-$K$ caching preserves model order. It stores FP32 head log-probabilities and scores the tail as one category with student tail mass $q(S^c)$. In exact arithmetic with exact masses, this is a lower bound on full KL by the log-sum inequality. The authors describe empirical rank agreement, and their repository tests a multi-candidate ranking on constructed inputs. These results apply to a different score. [Reader implementation](https://github.com/sammcj/mlx-kld/blob/3b84048a8f1b73c00e2de073127d4229c42ffa9f/mlx_kld/metrics.py#L465-L483) · [Ranking test](https://github.com/sammcj/mlx-kld/blob/3b84048a8f1b73c00e2de073127d4229c42ffa9f/tests/test_sparse_kld.py#L64-L97) · [Authors' report](https://github.com/sammcj/mlx-kld/blob/3b84048a8f1b73c00e2de073127d4229c42ffa9f/README.md#L189-L195)
- A Qwen3.8-27B GPTQ model card reports a top-512 plus tail-bound evaluation of RTN and GPTQ in Splash; it reports agreement within 2% of full-vocabulary KL and gives comparisons of several quantization formats. The description does not identify Asher's cache or establish a pairwise coverage theorem. Sparse Logit Sampling (ACL 2025) separately characterizes top-$K$ bias in distillation and proposes a sampling correction for training the student. [Model card, “Quality vs bf16” and “Other quants in Splash”](https://huggingface.co/mlx-community/Qwen3.8-27B-GPTQ-4bit/blob/99606080438f3908991dfc2c21fe2cdac34f89be/README.md) · [Anshumann et al., main paper](https://aclanthology.org/2025.acl-long.885.pdf)

The source and literature search on 2026-12-06 covered the pinned upstream writer, scorer, report generator, tests, public benchmark, issue tracker, analogous scorers, and searches combining “mlx-kld”, “shared floor”, “rank preservation”, “quantization”, “top-k” and “certificate”. These sources supply an existing selection task, self-score, empirical rank checks and related error baselines. No pair-specific deterministic full-teacher ordering certificate for Asher's exact BF16 writer and guarded reader was located in this search.

## Replaying the ranking statistic

`experiments/rank_consumer.py` accepts arrays of logits or decoded cache heads and replays the mean-KLD statistic. For an actual shard, use its stored IDs and widened BF16 values directly. `encode_teacher` reproduces the writer's order of operations with NumPy and rounds finite FP32 head values to the nearest BF16, ties to even. Exact boundary ties and roundoff in the preceding FP32 log-normalization can yield different selected IDs or BF16 values on different backends.

```python
from experiments.rank_consumer import aggregate_scores, cached_kld_rows, encode_teacher

ids, head = encode_teacher(teacher_logits, top_k=32)
rows = cached_kld_rows(ids, head, student_logits, teacher_logits.shape[-1])
stats = aggregate_scores(rows, mask=attention_mask, score_window=(256, 512))
```

For a sequence-by-position matrix, `stats["mean"]` is the token-weighted consumer statistic. `stats["by_sequence"]` additionally gives binary64 descriptive means by sequence. A flat stream accepts a per-position `sequence_ids` array, which may be set to document IDs if the intended independent units are documents. Note which unit is used when reporting the standard error. `dtype=np.float64` on both scoring and aggregation evaluates the same discrete cache with higher precision; default FP32 is the portable source replay. Neither mode reproduces an MLX model forward pass.

```sh
python tests/rank_consumer.py
python tests/rank_consumer.py --upstream-source /path/to/mlx-kld-320fd6e3
python tests/rank_consumer.py --upstream-source /path/to/mlx-kld-320fd6e3 --native-mlx
```

The first two commands passed locally on Windows with NumPy 2.2.6. Tests cover BF16 midpoint rounding, selection before rounding, the $V-1$ cap, the low- and high-mass log branches, a rounded head exceeding unit mass, a padded student vocabulary, clipping before the mean, nonfinite rows, and unequal contributions by sequence. Raw scores are compared to an independently expanded dense sum. The second command runs the original NumPy `Aggregator` and compares its mean, clustered standard error and counts. The third command is provided for native MLX comparison on Apple silicon and was not run here. All these fixtures are constructed independently of model-panel outcomes.
