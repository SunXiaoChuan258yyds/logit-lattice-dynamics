# Stochastic next-token updates at a tied output head

## Full vocabulary

A reinitialized next-token head used Pythia's frozen previous-token embedding and all 50,304 output classes. The calibration-only frequency rule selected newline, period, comma and the leading-space token for “the.” In 768 posts per split these contexts supplied 25,736 calibration, 26,714 update and 25,868 validation next tokens. The off-diagonal inner products of the four augmented features ranged from 0.548 to 0.800. Each update transferred a gradient between different contexts.

| Spacing | Batch size | Observed change | Conditional 95% Monte Carlo interval |
|---:|---:|---:|---:|
| 11 | 2 | +0.001787 | [+0.001732, +0.001843] |
| 11 | population | −0.001277 | exact on the scored document sets |
| 8 | 2 | −0.001901 | [−0.001959, −0.001844] |
| 8 | population | −0.002231 | exact on the scored document sets |
| 16 | 2 | +0.012467 | [+0.012411, +0.012523] |
| 16 | population | +0.000984 | exact on the scored document sets |

All changes are nats per eligible next token from the flat starting loss of log(50,304). At the locked spacing of 11, the calibration forecasts were +0.001665 and −0.001309 for two examples and the population. The measured signs also differed between batches of four and sixteen. Mean absolute prediction errors across the 15 finite batch-width conditions were 0.00004675 for the calibrated finite-batch forecast, 0.00345090 for the calibration population direction and 0.00410499 for zero change. The dense weight-update and softmax audit agreed with direct threshold-state scoring within $2.1\times 10^{-16}$ nat.

The primary Monte Carlo interval conditions on both finite document sets. A subsequent exact check integrated the two-example law algebraically, using four-by-four context target-collision probabilities. At spacing 11 it gives +0.00175686 on the holdouts, 1.09 Monte Carlo standard errors below the primary measurement. An additional 2,000 independent resamples of the two sets of files gave percentile intervals [+0.00164143, +0.00186858] for two examples and [−0.00137142, −0.00118012] for the population update. This document sensitivity analysis was added after the numerical lock. Its unit is a post file. Quotations, threads and cross-posts may induce dependence between files.

## Binary readouts

The closest selected lexical pair was “would/will.” Calibration counts were 234/213, update counts 261/274, and validation counts 253/237. The prevalence ranking changed in the update set. At width 1, the measured expected draw changes for batches of 2 and 3 were +0.006045 and +0.006042. Corresponding mean-probability changes were +0.000572 and +0.000390. All 18 contrasts of an even size with the following odd size across all pair-width settings fell below the registered three-Monte-Carlo-standard-error threshold. The maximum absolute statistic was 2.694. These comparisons reuse words and overlapping widths.

Across batch sizes 2, 4, 8, 16, 32 and 64 the descriptive log--log slopes of the raw changes for “would/will” were −0.456 and −0.695. The ideal balanced slopes are −1/2 and −1. The raw ensemble slope deviated appreciably from −1. The finite corpus supplies two different target prevalences and nonzero population-direction changes.

For “but/so,” the calibration, update and validation counts were 294/179, 349/190 and 324/176. At locked width 0.731671 the observed two-example change was +0.000474, versus −0.001726 at the population direction. The preregistered 2,000 document bootstraps integrate the batch law within each replicate. Their intervals [−0.001277, +0.001947] and [−0.003179, −0.000494] failed the criterion that both exclude zero. Across fixed widths and finite batch sizes the MAEs for “would/will” were 0.000116, 0.003441 and 0.003895 for the finite forecast, the population forecast and zero. For “but/so” they were 0.001104, 0.001239 and 0.001395. The second pair had materially worse document transfer.

## Scope and prior results

The one-step experiment uses public language-model features and naturally paired next tokens, starts from exactly tied logits and deliberately applies a shared stochastic logit grid. Its primary result is a change of sign when only update batch size changes on fixed documents, spacing and features. The exact finite-state tests check the multi-step covariance algebra. Measurements of ordinary native precision in a trained transformer appear in the separate checkpoint study.

The central binomial coefficient and square-root order for the mean absolute imbalance of a balanced binomial are classical. Berend and Kontorovich give the general binomial mean absolute deviation in Eq. (1). The stochastic-head calculation identifies which loss measures that imbalance and when even and odd batch sizes coincide. Finite-step covariance recursions are also established tools in SGD analysis. Liu, Ziyin and Ueda derive discrete stationary covariances for quadratic models. Here mutually exclusive phase splits produce rank-specific state-dependent noise and a distinct response time for each pair of logit gaps. [Berend and Kontorovich (2013)](https://doi.org/10.1016/j.spl.2013.01.023) [Liu, Ziyin and Ueda (2021)](https://proceedings.mlr.press/v139/liu21ad.html)

## Reproduction

The protocol was pushed at `c6f0cae738fd7c46f073b7a122c932537304a917`. The calibration choices, numerical forecasts and scoring implementation were pushed at `fb116713eb5f5929f34b257fb0a2dbf11104d8b8` before reading the update or validation file bodies. The corpus and checkpoint hashes, tokenizer identifiers, feature Gram matrix and exact membership rule are in the protocol and forecast directory. The second check reads each assigned public file again, reconstructs its token counts, computes the full-vocabulary population and two-example results directly from frequencies, and reproduces the bootstrap sensitivity calculation. No original text or model weights are bundled.

```sh
python experiments/noise_natural.py predict
python experiments/noise_natural.py score --lock fb116713eb5f5929f34b257fb0a2dbf11104d8b8
python experiments/noise_checks.py
python experiments/noise_checks.py --documents --model /path/to/pinned/pythia-14m --archive /path/to/20news-bydate.tar.gz
python tests/noise_math.py
```

The natural experiment uses NumPy, PyTorch, Transformers, Tokenizers and Safetensors. Pass `--model` to the first two commands to use local weights, or allow the revision-pinned download. For check-only environments, `noise_checks.py` without `--documents` requires NumPy and the checked-in tables. The exact mathematical tests use only Python's standard library.
