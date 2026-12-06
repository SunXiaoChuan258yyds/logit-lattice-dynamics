# Pythia-1B on the transferred loss budget

On 64 calibration documents, the audit placed the four ordinary Pythia-1B heads below 0.002 nat/target and the five deliberately shifted heads above it. All nine held-out means on 128 separate test documents agreed. Each marginal 95% document interval lay entirely on the predicted side of the budget. The guarded rule issued a decision for every operation.

The same 20 Newsgroups documents, target positions, budget, 2% contamination sensitivity, baselines and bootstrap were used for the OPT pilot. The checkpoint contains 1,011,781,632 parameters and an untied 50,304-by-2,048 output matrix. Both the backbone and the reference projection used FP32 on the RTX 4060 Laptop GPU. All low-precision projections used the stated native CUDA dtypes. [OPT results](../transfer/README.md) · [Protocol lock](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/b36a45fea2fad89752713e7df7504b62a983f124) · [Numerical lock](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/72be1613c2d6bdb1863918c9fbd7f4a526ce560e).

| Head | Calibration KL | Guarded forecast interval | Budget call | Held-out excess [95% paired document interval] |
|---|---:|---:|---|---:|
| BF16 natural | 0.000161 | [-0.000694, +0.001021] | under | +0.000322 [-0.000427, +0.001079] |
| BF16 centered | 0.000210 | [-0.000777, +0.001209] | under | +0.000282 [-0.000651, +0.001210] |
| FP16 natural | 0.000003 | [-0.000109, +0.000106] | under | -0.000085 [-0.000174, +0.000003] |
| FP16 centered | 0.000003 | [-0.000123, +0.000129] | under | +0.000030 [-0.000074, +0.000136] |
| BF16 +128 | 0.029619 | [+0.018261, +0.040839] | over | +0.032861 [+0.022557, +0.043134] |
| BF16 +512 | 0.436785 | [+0.381137, +0.492522] | over | +0.451801 [+0.407671, +0.495745] |
| BF16 −512 | 0.114898 | [+0.070219, +0.159292] | over | +0.102664 [+0.082274, +0.121497] |
| BF16 +1024 | 1.469639 | [+1.353327, +1.583769] | over | +1.425690 [+1.338488, +1.512589] |
| FP16 +512 | 0.007382 | [+0.002219, +0.012794] | over | +0.007685 [+0.002708, +0.012819] |

The observed mean lay inside the guarded calibration bands for 9/9 operations. All held-out document intervals excluded the budget.

## Forecast accuracy and natural fine ordering

| Predictor | Ordinary MAE | Stress MAE | All MAE | Ordinary pairs / 6 | Stress pairs / 10 | All pairs / 36 | Budget side / 9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Teacher-weighted forward KL | 0.000087 | 0.014949 | 0.008343 | 5 | 10 | 35 | 9 |
| Half vocabulary variance | 0.000168 | 0.179270 | 0.099669 | 5 | 9 | 34 | 9 |
| Clean logit spacing | 0.000051 | 0.305840 | 0.169934 | 5 | 10 | 35 | 9 |
| Labeled calibration loss | 0.000316 | 0.012180 | 0.006907 | 2 | 10 | 32 | 9 |
| Zero change | 0.000180 | 0.404140 | 0.224602 | 1 | 3 | 15 | 4 |

The registered budget gate passed. The registered point-accuracy gate failed. Clean logit spacing had lower ordinary-head MAE than teacher KL, and labeled calibration had lower MAE across all nine heads. Teacher KL ordered five of the six ordinary pairs correctly. All six paired intervals contained zero. The table gives signed excess-loss differences, A minus B, with marginal 95% intervals.

| A | B | Observed A minus B [95%] | Frozen KL order correct |
|---|---|---:|---|
| BF16 natural | BF16 centered | +0.000040 [-0.001220, +0.001274] | No |
| BF16 natural | FP16 natural | +0.000407 [-0.000356, +0.001172] | Yes |
| BF16 natural | FP16 centered | +0.000292 [-0.000454, +0.001045] | Yes |
| BF16 centered | FP16 natural | +0.000367 [-0.000570, +0.001300] | Yes |
| BF16 centered | FP16 centered | +0.000252 [-0.000697, +0.001203] | Yes |
| FP16 natural | FP16 centered | -0.000115 [-0.000263, +0.000022] | Yes |

The largest absolute FP32 gauge discrepancy was 0.000210 nat/target. The registered tolerance was 0.002. Calibration and test measurement took 119.9 and 28.3 s, including model loading, feature extraction, all nine projections and recording. Peak allocations were 4.15 and 4.17 GB. The guarded interval allows an unverified 2% deviation from the clean distribution through gross contamination. Held-out document intervals instead describe the sampling variation of observed hard targets. These two checkpoint panels do not estimate an effect of parameter count in isolation.

## Reproduce

Use the CPU commands from the repository root. An independent implementation checked 135 scalar/vector comparisons and the budget gate from document sums and bootstrap multiplicities. The maximum difference was 1.11 × 10⁻¹⁵. [Stored forecasts](../../forecasts/transfer-1b/predictions.json) · [All score comparisons](summary.json) · [Hardware and exact input hashes](run.json).

```sh
python experiments/transfer_score.py --cal forecasts/transfer-1b/calibration.csv.gz --fit forecasts/transfer-1b/predictions.json --observed results/transfer-1b/heldout.csv.gz --output reproduced/transfer-1b-summary.json
python experiments/transfer_check.py --panel transfer-1b
python experiments/transfer_table.py --panel transfer-1b
```

The heavy commands require the pinned checkpoint, the original corpus archive, CUDA and the recorded stack including Accelerate 1.6.0. They write tracked records. Run in a separate checkout, using the official model files whose hashes appear in the runtime manifest. Restore the public calibration records before verifying the original numerical lock because runtime metadata changes on repeated calibration. [Official Pythia-1B checkpoint](https://huggingface.co/EleutherAI/pythia-1b/tree/f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2).

```sh
python experiments/transfer_1b.py calibrate --lock b36a45fea2fad89752713e7df7504b62a983f124 --model PYTHIA_1B_DIR --cache CORPUS_DIR
git restore --source 72be1613c2d6bdb1863918c9fbd7f4a526ce560e -- forecasts/transfer-1b
python experiments/transfer_1b.py reveal --lock 72be1613c2d6bdb1863918c9fbd7f4a526ce560e --model PYTHIA_1B_DIR --cache CORPUS_DIR
```
