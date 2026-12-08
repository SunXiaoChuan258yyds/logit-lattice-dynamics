# Position sampling and the full Flash-Next ranking

The finite target is the mean of the 20,480 published position-level KL differences for the same two EXL3 captures on ten WikiText-2 windows. This calculation uses the October 24, 2026 revision of the publisher's two full numerical reports. It requires no raw logits or inference. Lower KL wins. Define the difference as turboderp minus XeStrata. The population difference is **−0.002787749934** nat per position. [turboderp report](https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits/blob/5294aa9ab94b0956742fc4c6528c21c1c3c08e42/results/kl-wiki2-td.json) · [XeStrata report](https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits/blob/5294aa9ab94b0956742fc4c6528c21c1c3c08e42/results/kl-wiki2-xe.json)

Previous work at commit `9830f90dc6efff1546349f0f52cff7159be760f5` already measured ranking reversals on this population. Sampling two eight-position blocks from each of four strata in each window gave 2,998 reversals in 10,000 draws over 640 positions. The historical 127-individual-position cap allocated 13 positions to each of seven windows and 12 to each of three. It gave 3,967 reversals in 10,000 draws. The observed 160-position and 40-position reversals are already documented. The four rows below give the equal-count, individual-position designs requested here. [Earlier 640-position calibration](../../../../../../results/rank-public-transfer/population-calibration.json) · [Historical caps and allocations](../../../../../../results/reference-storage/budget-ledger.csv) · [Earlier choice frequencies](../../../../../../results/reference-storage/budget-designs.csv) · [Exposure audit](../exposure-audit/README.md)

## Equal sampling within every window

Draw $k$ distinct positions uniformly without replacement from each of the ten fixed windows. Windows are independent under the sampling design. At a sampled position use the same index for the two candidates and retain their difference. Denote the finite-population difference in window $h$ at position $i$ by $d_{hi}$. Write $N=2048$, $H=10$, $S_h^2=\sum_i(d_{hi}-\bar d_h)^2/(N-1)$, and $\mu=H^{-1}\sum_h\bar d_h$. The sample estimator averages the ten window sample means. Its exact design variance is

$$
V_k=\frac{1}{H^2}\sum_{h=1}^H\left(1-\frac{k}{N}\right)\frac{S_h^2}{k}.
$$

Here $\mu<0$. A reversed strict ranking requires $\widehat\mu>0$. The one-sided Cantelli inequality gives $\Pr(\widehat\mu>0)\leq\Pr(\widehat\mu-\mu\geq-\mu)\leq V_k/(V_k+\mu^2)$. The bound uses the full finite-population variance. It requires no distributional approximation.

| Positions per window | Total positions | Exact design variance | Design SE | Reversal probability (MC) | MC SE | One-sided upper bound |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 40 | 0.0004470722036 | 0.02114408 | 43.698% | 0.157% | 98.291% |
| 16 | 160 | 0.0001111118784 | 0.01054096 | 38.689% | 0.154% | 93.463% |
| 64 | 640 | 2.712179709e-05 | 0.00520786 | 29.177% | 0.144% | 77.728% |
| 256 | 2,560 | 6.124276761e-06 | 0.00247473 | 12.986% | 0.106% | 44.073% |

With four positions per window, 43,698 of 100,000 sample means selected XeStrata, while the full population favored turboderp. Even at 256 positions per window, 12,986 of 100,000 sample means selected XeStrata. There were zero ties at all four sizes. These reversals use the exact published per-position scores and therefore can occur even with perfect scoring of the sampled positions.

Monte Carlo probabilities use 100,000 sampling replicates with PCG64 seed 20261208. Each replicate uses independent partial Fisher–Yates permutations in its ten windows. The four sample sizes use nested prefixes of the same permutations. The MC standard errors concern the estimated probabilities at each size. The JSON also reports marginal 95% Wilson intervals, the observed variance across draws, the population variance within each window, and both source SHA-256s. [Complete outputs](design.json) · [Calculation](audit.py)

The calculation conditions on these two captured implementations, these ten windows and the uniform individual-position design. The December 8 hash-selected sample is already fixed. The probabilities describe hypothetical random samples taken under the specified design. They do not constitute an error probability for an already observed decision or an estimate across other models.

From the repository root, run the command below. The input directory must contain the two hash-checked publisher reports linked above.

```powershell
python research/prospective-audit/selfrun-common-input/external-demand/flash-next/sampling-risk/audit.py --reports ../flash-next-raw/results
```
