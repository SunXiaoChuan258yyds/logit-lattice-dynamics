# Choosing actual logit codes on AG News

The writer knows the full clean teacher distribution and chooses a physical cache packet before seeing the next token. Each one-byte format tag, block offset, scale, vocabulary index, probability value and alignment bit is charged to the representation. Every measured packet was decoded before evaluating full-vocabulary forward KL and signed next-token excess relative to FP32. [Adjacent-code design lock](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/f0ed5a491d113e21b7f64152ebf894c55a4afbef) · [Additional whole-grid design lock](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/46b90367ea330988094505452f0188efbb447df2)

## What changed at four bits?

The exact adjacent-code writer reduced mean U4 forward KL by 2.22–3.37% relative to nearest rounding. The registered prediction required 15% on at least two checkpoints and failed on all three. An optimized additive threshold matched the exact sorting rule within 0.08% of mean KL on every checkpoint, passing the registered 1% criterion. The prespecified saving of 0.15 bit/logit in the format menu also failed on all three. [All budgets, uncertainty intervals and timing records](summary.json)

| Checkpoint | Nearest mean KL | Exact mean KL | Exact reduction [paired document 95%] | Additional reduction over optimized midpoint | U4 rows passing 0.01, nearest / exact / midpoint / sparse |
|---|---:|---:|---:|---:|---:|
| DistilGPT2 | 0.011005 | 0.010761 | 2.22% [1.75%, 2.95%] | 0.0792% | 463 / 474 / 473 / 577 |
| OPT-125m | 0.009492 | 0.009172 | 3.37% [2.73%, 4.10%] | 0.0386% | 673 / 680 / 680 / 658 |
| Pythia-1B | 0.009256 | 0.009024 | 2.51% [2.16%, 2.90%] | 0.0766% | 607 / 613 / 613 / 828 |

Each checkpoint has 1,024 rows. Optimizing the fractional threshold gave 474, 680 and 613 passes. The maximum observed U4 KL under nearest / exact / FP32 sparse storage was 0.07929 / 0.04431 / 0.15159 at DistilGPT2, 0.07338 / 0.06655 / 0.13310 at OPT, and 0.05723 / 0.05573 / 0.07153 at Pythia. The representation with more budget passes can have a larger maximum or mean. The exact-minus-nearest signed target excess was −0.00231 [−0.00837, +0.00433], −0.00174 [−0.00874, +0.00530] and −0.00096 [−0.00608, +0.00517] nat/target. Despite its KL optimum, the exact choice increased the observed target loss by more than `1e-10` nat on 111, 197 and 86 rows. The largest such increases were 1.64, 1.49 and 1.22 nats.

| Checkpoint | Nearest menu | Exact adjacent menu | Paired saving [95%] | Sparse menu | Exact grid plus sparse menu |
|---|---:|---:|---:|---:|---:|
| DistilGPT2 | 6.3963 | 6.3358 | 0.0605 [0.0400, 0.0820] | 5.3925 | 5.1230 |
| OPT-125m | 5.6501 | 5.6052 | 0.0449 [0.0273, 0.0654] | 5.0212 | 4.3367 |
| Pythia-1B | 5.7933 | 5.7298 | 0.0635 [0.0449, 0.0811] | 4.1780 | 4.1076 |

Entries are mean bits/logit when actual row KL must be at most 0.01. Every menu includes the same E4M3FN, INT8, BF16 and FP32 alternatives. At the 0.002 and 0.03 sensitivity budgets the combined grid/sparse menu also had the lowest cost at every checkpoint. At U2, exact selection reduced mean KL relative to nearest by 21.84%, 17.64% and 32.80%. Yet the same-byte sparse representation achieved much lower mean KL at every checkpoint: 0.03268, 0.02148 and 0.01407 versus 0.21168, 0.18118 and 0.16438 for the exact adjacent U2 encoder. At U3 the adjacent reductions were 6.21%, 5.34% and 8.32%. Changing the stored representation was the more consequential decision on these rows.

Median U4 selection plus serialization times for the exact writer were 9.16, 8.84 and 9.04 ms per row, against 1.14, 1.12 and 1.14 ms for nearest, 8.46, 8.21 and 8.41 ms for optimized midpoint, and 5.66, 5.53 and 5.71 ms for the sparse writer. Clean probabilities and reusable grid setup are excluded from these figures. The grid setup includes endpoint formation and the prefix increments required for the exact scans. The archive gives its time and separate decoding time. These are single-machine CPU encoder timings with CUDA model inference.

## Sample and byte budgets

Of 7,600 distinct AG News test records, 1,069 had at least 65 tokens under all three tokenizers. The registered hash ranking selected 128. Each supplied eight next-token positions per checkpoint. Consecutive groups of up to 64 centered logits share an FP32 minimum and an FP32 scale. U2, U3 and U4 therefore cost approximately 3, 4 and 5 bits per logit, respectively. All real packet sizes include the tag and partial last byte. The cache stores relative logits for future softmax evaluation. The output projection and backbone ran in FP32 with TF32 disabled.

The same-grid controls used nearest-even rounding, an optimized shared additive threshold, and an optimized shared fractional threshold. The latter two search every prefix in their respective sorted orders and score each using the actual KL criterion. The sparse control writes as many retained vocabulary indices and log probabilities as fit exactly into the same number of bytes, along with a uniform omitted-tail log probability. Each index takes two bytes, each retained value takes four, and the count, tag and tail value take seven in total. The additional 32-document comparison uses the same layout with two bytes per retained log probability and uses the released space to retain more tokens. This FP16 sparse control was requested after the whole-grid addendum was frozen and before its outcomes were available.

Forward KL uses the clean model as the target distribution. Signed next-token excess uses the observed wordpiece as the target. Each interval resamples whole news records in pairs; different records may describe related events. The sample selects longer snippets, and no claim is made about all short news articles or overlap with checkpoint pretraining. The source card lists an unknown license. Download the pinned original to rerun inference; the release contains hashes and measurements. [AG News source and license field](https://huggingface.co/datasets/fancyzhx/ag_news) · [Pinned parquet](https://huggingface.co/datasets/fancyzhx/ag_news/tree/eb185aade064a813bc0b7f42de02595523103ca4/data)

## What does the whole-grid comparison certify?

The additional control uses the first 32 documents in the design's hash order and permits all sixteen values on each already fixed U4 grid. This allows a code whose error exceeds the adjacent-rounding envelope. The writer sorts every successive grid transition by its exponential-to-linear slope. The order within each coordinate is already increasing, so each global prefix defines a legal packet. The full objective is evaluated along this path with blockwise compensated prefix offsets. Near-minimizing prefixes are packed and decoded again, and their KL is computed from the actual decoded errors. [Algorithm and rerun](../../experiments/encoder_whole.py) · [Whole-grid outcomes and paired intervals](whole-summary.json)

A direct membership check identifies when a chosen optimum already satisfies the adjacent restriction. For each coordinate with a positive lower adjacent code, its transition into that code must appear in the prefix. When the upper adjacent code is below the largest grid code, the first transition above that upper adjacent code must stay out. These conditions define an interval of permitted prefix lengths. When a globally best prefix lies in that interval, both objectives take the same minimum. A common shift of all logits also preserves the distribution. The archive contains the two prefix limits, the chosen prefix length, a direct count of coordinates outside the adjacent brackets and the range of the difference from the selected adjacent vector.

| Checkpoint | Adjacent mean KL | Whole-grid mean KL | FP32 / FP16 sparse mean KL | Rows with lower whole-grid KL by more than `1e-10` | Rows passing 0.01, adjacent / whole / FP16 sparse |
|---|---:|---:|---:|---:|---:|
| DistilGPT2 | 0.01075036 | 0.01072691 | 0.01483127 / 0.00736524 | 4 / 256 | 125 / 125 / 190 |
| OPT-125m | 0.01018675 | 0.01006757 | 0.01107943 / 0.00574513 | 20 / 256 | 163 / 163 / 211 |
| Pythia-1B | 0.00951051 | 0.00948507 | 0.00621905 / 0.00278653 | 4 / 256 | 148 / 148 / 240 |

The largest rowwise KL reductions relative to adjacent selection were 0.004464, 0.008957 and 0.003330 nat. The full grid changed the realized value on some rows but added no passes at the primary budget. On 252, 230 and 252 rows, respectively, the chosen full-grid prefix fell within the adjacent-code interval. The FP16 sparse representation retained more individual tokens at the same byte count, with lower mean KL and more passes than the full grid at all three checkpoints. Its compression family and the full grid give different feasible probability distributions.

Whole-grid minus adjacent signed target excess was +0.000828 [−0.001364, +0.003555], +0.005854 [+0.001122, +0.011718] and +0.000833 [+0.000107, +0.001903] nat/target. In this exploratory comparison the OPT and Pythia unadjusted paired document intervals lie above zero. Minimizing forward KL can therefore leave true next-token scoring worse even on average over this subset. Median whole-grid sweep, candidate re-packing and verification times were 234, 224 and 273 ms/row. FP16 sparse encoding plus decoding took 5.82, 5.46 and 6.30 ms, respectively. Re-evaluation of the best physical packets agreed with the compensated full sweep to within `2.84e-14` nat on every row.

Raw data are available for all three checkpoints. The main rows contain actual KL, target loss, bytes, packet hashes and timings. The additional rows contain whole-grid packet hashes, prefix indices, sparse FP16 measurements and comparisons to the main records. Hashes from the common fallback packets are in the corresponding `*-fallback-digests.csv.gz` tables. [DistilGPT2 main](distilgpt2-rows.csv.gz) · [OPT main](opt-125m-rows.csv.gz) · [Pythia main](pythia-1b-rows.csv.gz) · [DistilGPT2 whole grid](distilgpt2-whole.csv.gz) · [OPT whole grid](opt-125m-whole.csv.gz) · [Pythia whole grid](pythia-1b-whole.csv.gz)

## Reproduction

Python with NumPy suffices to reconstruct the tables and run independent checks from released observations. The numerical check enumerates 11,523 adjacent-code choices across 48 small physical grids, with exact agreement under direct scoring. A second check enumerates 349,440 positive-mass code tuples across 15 heterogeneous whole-grid cases. The largest absolute discrepancy was below `1.60e-16` nat. The independent decoder extracts little-endian integer codes using integer shifts. [Numerical checks](verification.json)

```sh
python experiments/encoder_score.py --out reproduced/encoder/summary.json
python experiments/encoder_whole_score.py --out reproduced/encoder/whole-summary.json
python experiments/encoder_verify.py --summary reproduced/encoder/summary.json --whole-summary reproduced/encoder/whole-summary.json
```

The physical rerun additionally requires the [stored checkpoint revisions and CUDA environment](../storage/README.md) and PyArrow. `--parquet-python` optionally supplies a separate Python interpreter with PyArrow. Both runs generate reference logits one document at a time. The whole-grid run replays the 128 original inputs to verify their clean-logit hashes and archive the physical eight- and sixteen-bit fallback packet digests. Only the registered 32-document subset receives the additional whole-grid and FP16 sparse encodings.

```sh
python experiments/encoder_experiment.py --lock f0ed5a491d113e21b7f64152ebf894c55a4afbef --parquet AG_NEWS_TEST_PARQUET --distilgpt2 DISTIL_DIR --opt-125m OPT_DIR --pythia-1b PYTHIA_DIR
python experiments/encoder_whole.py --lock 46b90367ea330988094505452f0188efbb447df2 --parquet AG_NEWS_TEST_PARQUET --distilgpt2 DISTIL_DIR --opt-125m OPT_DIR --pythia-1b PYTHIA_DIR
```
