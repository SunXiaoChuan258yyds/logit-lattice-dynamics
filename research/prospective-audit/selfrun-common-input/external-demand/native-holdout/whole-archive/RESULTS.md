# A complete external native archive

The 12,664,728,820-byte ttindall reference produced a 665,913,799-byte lossless archive and a 371,879,241-byte score-preserving archive. The difference was **294,034,558 bytes (44.155%)**. The forecast from 16 previously seen positions met its registered five-percentage-point tolerance. The 25,484 newly observed positions saved 44.170% on packets alone and 44.157% with the same header, token table and trailer included once. [Registration](PROTOCOL.md), [original teacher object](https://huggingface.co/datasets/ttindall/qwen4-35b-a3b-kld-study/blob/bce5604dd0ed3a2199de1e563f7e2e6dff117a06/qwen4-35b-a3b-bf16-base.kld).

| Old-row forecast | Predicted saving | Absolute error (percentage points) | Predicted threshold, compressed / raw |
|---|---:|---:|---:|
| pilot | 43.850% | 0.305 | 4 / 30 |
| holdout | 39.758% | 4.397 | 5 / 42 |
| all16 | 42.070% | 2.085 | 4 / 35 |

The observed strict payback thresholds are **4** scans from an existing complete compressed file and **45** with a separate raw-input read. Two distinct public candidate results motivate the two-scan scenario. If both evaluations share a single cold read the one-scan line applies. The three-scan line is an additional retrospective sensitivity for the three published executions, including the repeated Q6 run. The source does not report realized disk traffic or spending. [Evaluation records and run counts](../DEMAND.md).

| Charged candidate scans | Convert existing lossless file | Charge separate raw-input conversion | Both written once from a common input |
|---:|---:|---:|---:|
| 1 | -743,758,482 | -12,742,573,503 | +588,069,116 |
| 2 | -449,723,924 | -12,448,538,945 | +882,103,674 |
| 3 | -155,689,366 | -12,154,504,387 | +1,176,138,232 |
| 4 | +138,345,192 | -11,860,469,829 | +1,470,172,790 |

Both physical archives were reopened. The v1.1 production restore function decoded every row into a separate per-chunk and whole-file SHA-256 sink. The restored lossless SHA-256 matched the published `ca42cdb0a114c9192e6f854279725ed74be09ea43d91fbdcf082574b2d70f641`. The effective native restoration has SHA-256 `71d73cfb5619dc1354e896f22c11a4dac5ec9207124256dae97c6c2b5a6cdcda`. All 25,500 positions passed byte-exact lossless reconstruction and the effective checks of row header, labeled target, padding, active IDs/values and first decoded maximum under separate FP32 operations, true FP32 FMA and the encoder's widened surrogate. The reference contained 1 to 111,785 unfused active coordinates per row. The row ledger reports all three active counts and first maxima. The test used the historical candidates only for the published demand count. [Physical file receipts](result.json), [100 chunk receipts](chunks.json), [all row checks](rows.csv.gz).

Encoding and immediate row verification used 3121.5 CPU seconds on one logical CPU, with 3443.0 seconds inside the chunk operations. These timings include both encoders and the extra decodes and sufficient-information checks. Verification and acquisition are outside the modeled serving-byte totals. [Reproduction code](whole.py).
