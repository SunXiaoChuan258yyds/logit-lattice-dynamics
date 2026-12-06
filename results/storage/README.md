# How many bits does a rowwise KL budget buy?

On 59 WikiText-103 test articles, a probability-weighted error bound chose a smaller cache than the sharp range-only bound in two of three checkpoints by the registered margin of 0.25 bit per logit. A single unsorted tangent retained essentially all the saving. Trial-encoding the actual logits gave the smallest measured cache. Both numerical predictions were frozen before inference. [Protocol and decision thresholds](../../docs/STORAGE_PROTOCOL.md) · [Public design lock](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/2e08d112e616648a2660e175c9340d4e6e370168) · [All values and article intervals](summary.json)

Each checkpoint scored 16 target positions per article, giving 944 rows and 4,720 actual format round trips. The menu contains affine group-64 UINT4 with two FP32 coefficients per group, scaled E4M3FN, symmetric row-scaled INT8, BF16 and lossless FP32. Measured bytes include tags, scales, offsets and nibble padding. All three frozen backbones and reference heads ran in eager FP32 on CUDA with TF32 disabled. The FP8 and BF16 encoders used the physical PyTorch CUDA casts. The codec changes only the final row stored for subsequent softmax evaluation. [Encoding and envelopes](../../experiments/storage_formats.py)

## Primary budget of 0.01 nat per row

| Checkpoint | Range | Taylor | Tangent at zero | Scan | Trial-encoded KL | Range minus scan, paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| DistilGPT2 | 8.4753 | 9.0177 | 8.0006 | 8.0005 | 6.4182 | 0.4748 [0.3477, 0.6104] |
| OPT-125m | 8.0347 | 8.3991 | 8.0006 | 8.0006 | 6.1257 | 0.0341 [0.0087, 0.0680] |
| Pythia-1B | 8.3652 | 9.1786 | 8.0005 | 8.0005 | 5.7979 | 0.3647 [0.2715, 0.4664] |

Entries are bits per logit. The scan selected an eight-bit representation on every row. Range chose BF16 on 56, 4 and 43 rows, respectively. The tangent at zero changed 18, 25 and 9 format choices relative to the scan. Each change substituted INT8 for FP8, at two extra bytes for an entire vocabulary row. Its mean cost increases were 0.00000607, 0.00000843 and 0.00000303 bit/logit. The registered tolerance was 0.10. Trial-encoded KL selected UINT4 on 498, 590 and 693 rows. When the writer can try a deterministic codec on the current row, this last procedure directly minimizes bytes over the tested menu subject to realized KL.

| Checkpoint | Mean realized KL, scan | Mean target excess, scan [95%] | Mean target excess, trial encoding [95%] |
|---|---:|---:|---:|
| DistilGPT2 | 0.001733 | +0.001798 [−0.002156, +0.005666] | −0.003051 [−0.009421, +0.003102] |
| OPT-125m | 0.001651 | +0.001485 [−0.001931, +0.004913] | +0.000756 [−0.004759, +0.006169] |
| Pythia-1B | 0.001452 | +0.001218 [−0.001337, +0.003812] | +0.000231 [−0.005287, +0.005461] |

Positive target excess means the stored row assigned less probability to the observed next token than FP32 did. Each interval resamples whole articles in pairs. They describe variation within this fixed test panel. They give no replication across independently trained checkpoints.

## Tighter and looser budgets

| Budget | Checkpoint | Range | Tangent at zero | Scan | Trial-encoded KL | Uniform-cell budget breaches / 944 |
|---|---|---:|---:|---:|---:|---:|
| 0.002 | DistilGPT2 | 18.1442 | 15.4578 | 15.4493 | 8.4202 | 63 |
| 0.002 | OPT-125m | 16.8052 | 15.5171 | 15.5171 | 7.7126 | 42 |
| 0.002 | Pythia-1B | 18.6612 | 14.8307 | 14.8222 | 7.4252 | 50 |
| 0.03 | DistilGPT2 | 8.0008 | 8.0005 | 8.0005 | 5.0298 | 0 |
| 0.03 | OPT-125m | 8.0008 | 8.0005 | 8.0005 | 5.1311 | 0 |
| 0.03 | Pythia-1B | 8.0008 | 8.0005 | 8.0005 | 5.0542 | 0 |

Every certified choice met its realized budget at all three thresholds. The uniform-cell estimate had zero breaches at 0.01 and 0.03. The assumption underlying that estimate gave 155 breaches among the 2,832 rows at 0.002.

An additional descriptive check paired each upper certificate with the scan's stored signed-vertex lower endpoint. If every cheaper format has a vertex above budget, the chosen row cost is minimal for the specified coordinate-wise box. Accounting for the `1e-10` numerical guard, these endpoints established the minimum on 889, 880 and 865 rows at the primary budget. These comparisons use binary64 evaluation. Independent coordinate errors describe the allowed box. Its maximizer need not arise from the deterministic storage codec. The format-specific hypotheses and margins apply to the grid, centering and decoding arithmetic documented in the protocol.

## Measured cost and replay

For a complete five-format row audit, median times in milliseconds were 31.1/48.9/51.5 for the scan, 5.45/7.37/7.38 for the tangent and 13.8/17.5/17.7 for trial-encoding and scoring KL, in the checkpoint order above. Timing includes grid/radius preparation. The scan returns both a vertex and a tangent. The trial timing includes actual packing, unpacking and transfers for the CUDA casts. Every path has the same clean row and probabilities. Shared model inference, softmax and centering are excluded. A production implementation could stop after the first admissible format. These timings cover this single machine and this full-menu implementation.

The source has 60 articles. One failed the 513-token requirement. Two lines in an article on filters are displayed equalities with the same boundary characters as titles. Requiring the surrounding blank records used for WikiText headings recovered the intended article boundaries. Article membership and every input token digest were identical before and after this parser correction. [Comparison of all input digests](article-boundaries.json) · [Publisher, licensing and pinned split](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1)

From the repository root, the following commands rebuild and independently check every policy decision from archived observations using Python and NumPy. The optional physical rerun additionally requires PyTorch with CUDA, Transformers, Accelerate, PyArrow, the pinned parquet file, and the three pinned local checkpoints. `--parquet-python` can point to a separate Python installation containing PyArrow. The local caches contain full reference logits and are regenerated by the command below. The public row records contain scalar measurements and hashed article IDs. [DistilGPT2 observations](distilgpt2-rows.csv.gz) · [OPT observations](opt-125m-rows.csv.gz) · [Pythia observations](pythia-1b-rows.csv.gz)

```sh
python experiments/storage_score.py --out reproduced/storage/summary.json
python experiments/storage_verify.py --summary reproduced/storage/summary.json
```

```sh
python experiments/storage_logits.py --lock 2e08d112e616648a2660e175c9340d4e6e370168 --parquet PATH_TO_PARQUET --distilgpt2 DISTIL_DIR --opt-125m OPT_DIR --pythia-1b PYTHIA_DIR
python experiments/storage_formats.py
python experiments/storage_score.py
python experiments/storage_verify.py --check-cached-logits
```

An independent CPU decoder enumerated all finite E4M3FN magnitudes and used bitwise nearest-even BF16 rounding on three articles and four positions per checkpoint. On all 180 checked format records, it reproduced both KL and signed target loss to within `1.82e-12` nat. A separate scalar byte-minimization pass also recovered every published mean and format count. [Numerical checks](verification.json)
