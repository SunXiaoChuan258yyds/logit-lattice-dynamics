# How much ranking information is in the stored self-score?

This post-hoc diagnostic compares four intervals for the difference in full-teacher mean KL between two checkpoints. It uses all ten fixed-head SmolLM2 pairs, the 48 preselected EWT documents, all four positions per document and $K=512,8192,32768$. Decisions refer to this finite panel. The experiment adds the lower row endpoints and the upper row endpoints separately and divides by 192. An interval decides the corpus order if both endpoints are strictly positive or both strictly negative. [Frozen panel and primary hypotheses](RANKING_PROTOCOL.md)

## Same-data comparisons

Let $p$ be the original teacher distribution and $q_A,q_B$ the two students. Put $d_i=\ln q_{B,i}-\ln q_{A,i}$. The true row difference is $p\cdot d$, with negative values favoring $A$. Write $w$ for the pinned reader's unnormalized weights, $M=\sum_iw_i$, and $a=w/M$. A valid upper bound $\bar F$ for the raw teacher self-score gives the reverse KL radius $\rho=\bar F/M-\ln M$. The reader evaluates the bounds on the candidate logit differences and adds the enclosed difference of log normalizers afterwards. [Reader and self-score](RANK_CONSUMER.md) · [Derivations and existing theory](RANK_CERT_THEORY.md)

| Method in the output | Information and calculation |
| --- | --- |
| `cells_cap` | Bound each head probability using its BF16 rounding cell. Bound each omitted probability by the upper edge of the last retained entry. Maximize the linear gap over these boxes and total mass one. This comparator discards internal head ordering and the floor. |
| `pinsker` | Use $a\cdot d\pm(\max d-\min d)\sqrt{\rho/2}$. Account for roundoff in the reconstructed center. |
| `floor_el` | Use $z-\exp(\sum_i a_i\ln(z-d_i)-\rho)$ for $z>\max d$. Its infimum is the sharp upper bound for the reverse-KL ball. The implementation uses a feasible multiplier, with a binned approximation only for choosing it. It evaluates the final conservative bound on every original coordinate. Apply the same calculation to $-d$ for the lower endpoint. |
| `joint` | If the omitted mass of $a$ is $\alpha$, the KL chain rule bounds the reverse divergence from a uniform tail to the true conditional tail by $\rho/\alpha$. Compute a bound $B$ on its conditional expectation of $d$. Use $B$ in the tail coordinate of the box-and-total-mass calculation, then intersect with `floor_el` and `cells_cap`. This uses the head cells and the same self-score. The joint relaxation need not attain either exact endpoint. |

The cap and floor methods have access to the same underlying cache fields. The self-score takes four bytes per position in the pinned implementation. Each rowwise inequality holds for every distribution admitted by that row's constraints. A common model behind the 192 teacher rows could further narrow the possible corpus means.

## Results on the registered panel

Each cell gives **corpus orders decided out of ten** and the average interval width in nats per token. Widths use the outward writer. The calibrated legacy calculation gives the same decision for every corpus pair and method. [Full 240-row comparison](../results/rank-floor/pairs.csv)

| $K$ | Head cells and tail cap | Pinsker | Reverse-KL ball | Joint |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 5 · 0.327122 | 0 · 4.714648 | 0 · 1.607665 | 5 · 0.327120 |
| 8,192 | 10 · 0.032612 | 0 · 0.861318 | 8 · 0.157343 | 10 · 0.032610 |
| 32,768 | 10 · 0.013319 | 6 · 0.282736 | 10 · 0.045992 | 10 · 0.013126 |

Applied to the reconstructed center and floor, the reverse-KL bound adds eight corpus decisions to Pinsker at $K=8192$ and four at $K=32768$. The head-cell and tail-cap comparator alone already decides all ten pairs at these two settings. The joint calculation adds zero corpus decisions to that comparator. Its interval widths at $K=32768$ decrease by 1.45% on average relative to the comparator's average width. Across the 1,920 position/pair comparisons at each $K$, both the cap comparator and the joint calculation decide 942, 1,821 and 1,881 respectively. Every interval contained its dense target on every row under both floor modes. These counts refer to the measured SmolLM2 family. They give no reversal rate for the published Qwen comparison.

## Two ways to supply the self-score

- **`calibrated_legacy`** uses the portable FP32 replay of the pinned self-score. For each $K$, the audit adds the largest observed shortfall against the outward writer across all 192 rows, plus $10^{-7}$ nat. This calibration used complete teacher rows. It encloses these particular inputs and provides no prospective tolerance for a new shard or a different reduction backend.
- **`upward_writer`** replaces the floor field with a four-byte FP32 upper bound computed while the complete teacher row is available. The reader needs only the retained IDs, their BF16 values, the bound and the candidate logits. The writer validates a fixed uniform log-probability tolerance of $10^{-4}$ against an enclosure of the entire pre-cast FP32 log-softmax row. This validation underlies the cell and cap bounds on this panel. A writer that fails this check needs a larger declared tolerance or must reject the row. Legacy records alone do not establish this condition.

The largest verified pre-cast log-probability error on the panel was $3.66\times 10^{-6}$. The legacy additions for the three $K$ values in ascending order were $2.61405\times10^{-6}$, $3.13602\times10^{-6}$ and $3.46010\times10^{-6}$ nat. As an independent check, the full 49,152-token floor was evaluated at 65-digit decimal precision for rows 0, 17 and 191 under every $K$. The nine stored outward values exceeded the recomputed values by $2.35\times10^{-11}$ to $1.87\times10^{-8}$ nat. Across ten pairs, the maximum difference between the dense mean gap here and the separate native scorer's mean was $3.06\times10^{-16}$ nat. [Calibration record](../results/rank-floor/audit.json) · [Separate native scorer](../results/candidate-ranking/pairs.csv)

For each distinct BF16 head value $h$, the writer encloses $\exp(h)$ with neighboring binary64 numbers around a 50-digit decimal evaluation. It accounts for summation error, bounds the residual using the actual FP32 cutoff, and applies the bounds to every term of $\sum_i w_i(\ln w_i-z_i+\ln Z)$, where $z$ is the teacher logit row. The full-vocabulary log normalizers use the shared Taylor interval procedure. The writer rounds the resulting upper value outward when storing it in FP32. Both lower and upper BF16 cell midpoints use the corresponding neighboring codes. This matters where the two neighboring gaps differ. A tail log-probability before the BF16 conversion cannot exceed the last retained pre-cast value. Expanding its upper cell edge by the validated log-probability tolerance therefore bounds every omitted true probability.

The ball calculation uses the represented positive offset $t=z-\max_i d_i$. It evaluates the lower bound on $\sum_i a_i\ln(1+(\max d-d_i)/t)$ with a power-of-two range reduction. For a mantissa $m$ between $1/2$ inclusive and $1$ exclusive, put $s=(m-1)/(m+1)$, so that its magnitude is at most $1/3$. After the term $2s^{25}/25$, the absolute log-series remainder is at most $2(1/3)^{27}/(27(1-1/9))$. The implementation subtracts a further allowance for the basic floating-point operations, accounts for the reconstructed center's $\ell^1$ error and for the weighted sum, and rounds the final exponential downward. The box calculation evaluates the dual at a feasible multiplier, so the optimization tolerance cannot make its upper bound too small. These arithmetic checks apply to the finite bounded panel and the stated writer. Numerical unit fixtures independently check the outward floor against 65-digit decimal arithmetic, including a rounded head with mass above one, and compare the ball solver against a two-token scalar solution.

## Reproduction

```sh
python tests/rank_floor_audit.py
python experiments/rank_floor_audit.py
python tests/rank_floor_audit.py --native
```

The experiment verifies the input panel and score-array hashes. Each 768-byte `upward-floor-k*.f32` file holds 192 little-endian upper bounds in the original panel order. `pairs.csv` reports the lower endpoint, dense full-teacher gap, upper endpoint, width, number of individually decided rows and smallest verified row coverage slack for every method and floor mode. The same payload-only result appears under both floor modes so comparisons can be made within either group. `audit.json` records the panel and script hashes, per-$K$ calibration additions and verified normalization tolerance. [Implementation](../experiments/rank_floor_audit.py) · [Small independent checks](../tests/rank_floor_audit.py) · [Machine-readable results](../results/rank-floor/)
