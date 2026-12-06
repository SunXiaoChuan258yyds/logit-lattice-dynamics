# Pythia-14m under final-logit rounding

The unshifted BF16 output cast passed the three registered specificity thresholds in each of two sources. No evaluated row had native spacing comparable with its full logit span. The two 95% paired document bootstrap intervals for signed hard-target cross-entropy were fully inside ±0.002 nat/token. The intervals for KL also lay below 0.001. There were 32 documents and 512 next-token predictions per source. These are document-sampling intervals conditional on a single frozen checkpoint. The bootstrap of the zero observed strong-spacing fraction returns zero in every resample, which gives no population bound for unobserved documents. [Registration](CHECKPOINT_PREREG.md) [Checkpoint revision](https://huggingface.co/EleutherAI/pythia-14m/tree/cf967c0a9a04383db6f7b1108d86b2962634b4ac)

| Source | Clean CE | Native BF16 minus clean CE [95%] | Reference-to-native KL [95%] | Strong-spacing rows |
|---|---:|---:|---:|---:|
| Inaugural | 4.55947 | −0.000388 [−0.001721, +0.000891] | 0.0001555 [0.0001467, 0.0001648] | 0/512 |
| Usenet | 4.80673 | −0.000485 [−0.001670, +0.000736] | 0.0001341 [0.0001259, 0.0001423] | 0/512 |

| Source | Grid width | Forecast excess | Exact phase excess | Mean draw excess [95%] | Finite-ensemble excess [95%] |
|---|---:|---:|---:|---:|---:|
| Inaugural | 1 | 0.03628 | 0.03586 | 0.03475 [0.03337, 0.03615] | −0.00061 [−0.00235, 0.00124] |
| Inaugural | 8 | 2.32184 | 1.71296 | 1.71510 [1.69048, 1.73880] | 0.11933 [0.08016, 0.16087] |
| Inaugural | 32 | 27.72036 | 6.56290 | 6.56327 [6.51417, 6.61234] | 1.10937 [1.01729, 1.20403] |
| Inaugural | 128 | 8.43254 | 8.43254 | 8.47768 [8.35675, 8.60467] | 2.40145 [2.27652, 2.53178] |
| Usenet | 1 | 0.03599 | 0.03560 | 0.03563 [0.03403, 0.03718] | 0.00097 [−0.00115, 0.00305] |
| Usenet | 8 | 2.30339 | 1.71596 | 1.71127 [1.67814, 1.74163] | 0.12152 [0.08825, 0.15604] |
| Usenet | 32 | 12.43373 | 6.64049 | 6.65380 [6.60276, 6.70422] | 1.08119 [1.01487, 1.14969] |
| Usenet | 128 | 8.44311 | 8.44311 | 8.41674 [8.32640, 8.50911] | 2.32692 [2.21814, 2.43906] |

At $h=32$ the high-resolution fallback overpredicted the loss in both sources. The combined forecasts were already incompatible with the fixed-logit upper bound given the clean rows. At $h=128$ all documents' positions qualified for the coarse-grid expression. The forecasts lay within the two document intervals for the measured draw excess. Agreement with exact phase integration tests two implementations of the same calculation on an artificial grid. A spontaneous training failure would require separate evidence. The exact excess reached 93.12% and 93.36% of the respective mean bounds. The empirical all-equal fractions 0.7320 and 0.7730 agree with forecasts 0.7325 and 0.7751 within the document intervals. All 4,096 row-width pairs respected the exact expected-loss bound. The largest difference between a direct fresh draw and the threshold evaluator was below $5.4\times10^{-13}$ nat.

The source-conditional output provides the always-flat comparator, wide-spacing plateau, high-resolution comparator and exact infinite-ensemble CE for every cell. It also includes Monte Carlo draw standard deviations. Fixed phases and equal document sizes permit paired comparisons. [Document-level forecasts](../results/checkpoint/predictions.csv) [Document-level observations](../results/checkpoint/observations.csv) [Full summary and intervals](../results/checkpoint/summary.json)

## Reproduction

From the repository root, use Python with NumPy to verify every source-width summary, the fixed-row upper bound and the paired percentile intervals from the anonymized document records.

~~~sh
python experiments/verify_checkpoint.py
~~~

To rerun the frozen forward passes, use Python 3.12, NumPy, PyTorch, Transformers, Tokenizers, Safetensors and Hugging Face Hub. The published runs used exact versions in the provenance file. An optional `--model-dir` points to an existing copy of the pinned model. Downloaded source archives live in a temporary cache with a fixed digest for each archive. The commands update the output files in the current checkout, so use a fresh clone for independent replication.

~~~sh
python experiments/checkpoint.py predict --lock 557101ff99dc3c4ecc4749027f1b6ff44239b8cd
python experiments/checkpoint.py score --lock 90e6238a2e93b93b9a1592ee3595040c4ed96f4e
python experiments/verify_checkpoint.py
~~~

Use the archived predictors and provenance in the score stage if a different platform changes their bytes. Running the score stage in a fresh checkout preserves the registered inputs. [Source and software provenance](../results/checkpoint/provenance.json)
