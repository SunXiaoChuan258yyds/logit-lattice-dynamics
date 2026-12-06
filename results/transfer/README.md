# A hard-target loss budget on OPT-125m

On the RTX 4060 Laptop GPU, 64 calibration documents placed four ordinary OPT-125m output heads below 0.002 nat/target and five deliberately shifted heads above it. All nine predictions agreed with the means on 128 separate test documents. The test intervals resolved eight decisions. The FP16 head with a +512 offset gave +0.006863 [0.001515, 0.012840], which spans the budget. No guarded forecast abstained. The clean-spacing, vocabulary-variance and labeled-calibration point forecasts also classified all nine means correctly. Predicting zero classified four correctly.

All operations share clean FP32 hidden states, a 50,272-token output head, 16 original next-token targets per document and one checkpoint. The 128 held-out documents are the same texts used for the earlier DistilGPT2/Pythia origin study. Previous outcomes on those models informed the stress settings. The protocol and numerical OPT forecasts were pushed before measurement of OPT test loss. [Protocol lock](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/8b184d65b9a1b556b2ea484c069da0317d579552) · [Forecast and scoring-code lock](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/60236c1d1a3d0930e613a5ddd032412b9d5a0d20).

| Output head | Calibration forward KL | Guarded forecast interval | Call at 0.002 | Held-out excess [95% document interval], nat/target |
|---|---:|---:|---|---:|
| BF16 natural | 0.000079 | [−0.000801, 0.000957] | Under | +0.000124 [−0.000480, 0.000740] |
| BF16 centered | 0.000137 | [−0.000633, 0.000914] | Under | −0.000210 [−0.000854, 0.000427] |
| FP16 natural | 0.000001 | [−0.000096, 0.000097] | Under | +0.000012 [−0.000048, 0.000073] |
| FP16 centered | 0.000002 | [−0.000094, 0.000097] | Under | +0.000132 [0.000043, 0.000221] |
| BF16 +128 | 0.030625 | [0.019792, 0.041608] | Over | +0.040032 [0.030643, 0.049241] |
| BF16 +512 | 0.454514 | [0.402244, 0.507408] | Over | +0.465069 [0.424903, 0.505705] |
| BF16 −512 | 0.140826 | [0.095704, 0.185966] | Over | +0.138356 [0.116358, 0.161428] |
| BF16 +1024 | 1.558348 | [1.425452, 1.684189] | Over | +1.473071 [1.377984, 1.568842] |
| FP16 +512 | 0.007690 | [0.002397, 0.012848] | Over | +0.006863 [0.001515, 0.012840] |

For the guarded forecast, a fraction 0.02 of the conditional token distribution may depart arbitrarily from the clean teacher. The assumed fraction is a sensitivity parameter. A 4,000-draw percentile bootstrap resamples calibration documents for the guarded endpoints and held-out documents for the observed intervals. Eight observed means lay inside the corresponding guarded forecast intervals. The centered FP16 mean exceeded its forecast upper endpoint by 0.000034 nat/target. Its held-out interval remained below the budget.

## Point forecasts and reversals

| Calibration forecast | Mean absolute error on ordinary 4 | On stress 5 | On all 9 | Correct ordinary ranks (of 6) | Correct stress ranks (of 10) | Correct all ranks (of 36) |
|---|---:|---:|---:|---:|---:|---:|
| Teacher-weighted forward KL | 0.000133 | 0.021708 | 0.012119 | 2 | 10 | 32 |
| Half vocabulary variance of native logit error | 0.000113 | 0.296555 | 0.164803 | 2 | 9 | 31 |
| Clean spacing | 0.000152 | 0.272315 | 0.151354 | 2 | 10 | 32 |
| Labeled calibration loss | 0.000137 | 0.025823 | 0.014407 | 4 | 10 | 34 |
| Zero change | 0.000119 | 0.424678 | 0.235985 | 4 | 3 | 18 |

The accuracy criterion required KL to beat spacing, vocabulary variance and labeled calibration both on all nine operations and on the four ordinary heads. It failed on the ordinary heads. Vocabulary variance and even a zero forecast had smaller errors there. KL ordered every stress pair correctly. Its four ordinary reversals all have paired intervals spanning zero, as shown below. Ties in point forecasts use the registered lexicographic order, which accounts for the zero forecast's rank counts.

| Operation A | Operation B | Observed mean A minus B [95%] |
|---|---|---:|
| BF16 natural | BF16 centered | +0.000333 [−0.000529, +0.001216] |
| BF16 natural | FP16 centered | −0.000008 [−0.000613, +0.000611] |
| BF16 centered | FP16 natural | −0.000221 [−0.000856, +0.000406] |
| BF16 centered | FP16 centered | −0.000341 [−0.000997, +0.000317] |

The maximum FP32 gauge discrepancy on any held-out target was 0.000216 nat. The registered tolerance was 0.002. Calibration and test measurement took 14.8 and 17.4 seconds, respectively, with peak PyTorch allocations of 1.08 GB in both stages. These durations include feature extraction and storage of several diagnostics. They measure this fixed experiment, without serving-throughput or new-training-seed replication.

## Replay

The lightweight commands below use Python and NumPy. The first recalculates the frozen calibration predictions and the observed summaries. The second independently recomputes document means with compensated summation and forms bootstrap means from multiplicities. Its 135 scalar/vector comparisons and decision check agreed within 6.66 × 10⁻¹⁶. The third regenerates the manuscript table. [Frozen predictions](../../forecasts/transfer/predictions.json) · [All 36 pair comparisons and per-operation results](summary.json) · [Environment and selection hashes](run.json).

```sh
python experiments/transfer_score.py
python experiments/transfer_check.py
python experiments/transfer_table.py
```

For new inference use the original CUDA-capable environment (PyTorch 2.14.0+cu126, Transformers 4.48.3, NumPy 2.5.5). Acquire the six files named in the runtime manifest from the fixed model revision, under its license. The corpus cache must contain the original 20news-bydate tarball under its SHA-256 filename; the measurement entry point also supports retrieval and checks the digest. Execute from a Git checkout containing the public locks. The commands regenerate tracked observations; use a separate checkout. Offline CPU reconstruction uses the numeric records alone. [Official OPT revision](https://huggingface.co/facebook/opt-125m/tree/27dcfa74d334bc871f3234de431e71c6eeba5dd6) · [20 Newsgroups source](https://people.csail.mit.edu/jrennie/20Newsgroups/).

```sh
python experiments/transfer_opt.py calibrate --lock 8b184d65b9a1b556b2ea484c069da0317d579552 --model OPT_MODEL_DIR --cache CORPUS_DIR
# The public lock includes the original calibration runtime metadata. Restore the frozen JSON
# and frozen observations from it before verifying the original prospective test.
git restore --source 60236c1d1a3d0930e613a5ddd032412b9d5a0d20 -- forecasts/transfer
python experiments/transfer_opt.py reveal --lock 60236c1d1a3d0930e613a5ddd032412b9d5a0d20 --model OPT_MODEL_DIR --cache CORPUS_DIR
```
