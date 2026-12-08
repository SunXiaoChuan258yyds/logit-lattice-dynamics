# Sensitivity to the standard error of the KL difference

We compared 15 files with Unsloth UD-IQ4_XS on Python documentation (E), German Wikipedia (W) and German Kubernetes documentation (K). Each comparison allows a top-1 agreement loss of 0.5 percentage points. The KL allowance is either twice the standard error of the mean KL difference or a fixed 0.0078 nat. The publisher used internal F/E acceptance texts, a V confirmation and a production decoder to select one file. The calculations here concern its separate neutral E/W/K table. [Model card](https://huggingface.co/sirfyyn/Qwen3.8-Flash-Next-FLE-GGUF/blob/92a2cb674dbe1a3a411cd1e1a5d5a7ed4ac6ddad/README.md#quality-kl-divergence-against-bf16) · [Release report, sections 2.3, 3 and 7](https://github.com/sirfyyn/FastLocalExperts/blob/25782689f4a5d274ba244280e2075e584c8585b3/index.html)

Each printed mean, marginal standard error and agreement rate varies by half its last displayed unit. We intersect these closed intervals with the nonnegative reals and bound percentages above by 100. For marginal standard errors in `[a,b]` and `[c,d]`, unrestricted correlation gives a difference standard error between `max(0,a-d,c-b)` and `b+d`. At zero correlation its square ranges from `a²+c²` to `b²+d²`. We compare nonnegative degradations by squaring both sides using exact fractions. A pass satisfies both gates throughout the resulting per-row envelope. A fail violates a gate throughout. An open comparison admits both outcomes under these bounds.

| KL allowance | E | W | K | All | Excluding UD-Q6_K_XL |
|---|---|---|---|---|---|
| Two standard errors, unknown correlation | 1/13/1 | 1/13/1 | 1/13/1 | 3/39/3 | 0/39/3 |
| Two standard errors, zero correlation | 2/13/0 | 1/13/1 | 2/13/0 | 5/39/1 | 2/39/1 |
| Fixed 0.0078 nat | 2/13/0 | 2/13/0 | 1/13/1 | 5/39/1 | 2/39/1 |

Counts give pass/fail/open. UD-Q6_K_XL exceeded the operator’s 120 GB RAM and passed on all three texts. For the released FLE-IQ3_M, all three judgments are open with unknown correlation. Zero correlation certifies E and K, while the fixed allowance certifies E and W. The publisher also quotes a K difference of +0.007 nat. Independently rounding that difference to three decimals would certify K under the fixed allowance. Its provenance relative to the rounded means is unspecified. The original per-position covariance and exact marginal standard errors are unavailable.

Run `python -I -S -B sensitivity.py` to verify [the per-row results](results.json) and `python -I -S -B check.py` for an independent endpoint enumeration and equality tests.
