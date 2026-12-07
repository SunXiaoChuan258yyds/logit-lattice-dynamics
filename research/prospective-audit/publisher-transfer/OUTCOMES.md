# Outcomes across three publishers

The eight primary procurement decisions use all 48 documents from each corpus for each checkpoint. B denotes bartowski, M denotes mradermacher i1 and Q denotes QuantFactory. The tolerance is 0.0001 nat per next-token distribution. Lower KL and lower observed target NLL are better. [Protocol](PROTOCOL.md) · [Locked predictions](predictions.json) · [Dense reveal](results.json)

## Dense teacher loss and decisions

| Checkpoint | Corpus | KL B | KL M | KL Q | Minimum | Runner-up gap | qeval | Smallest / largest | Certified | Bits |
|---|---|---:|---:|---:|:---:|---:|:---:|:---:|:---:|---:|
| SmolLM2-135M-Instruct | lambada | 0.0555109 | 0.0554113 | 0.1008093 | M | 0.0000996 | B | Q / M | M | 16 |
| SmolLM2-135M-Instruct | wiki | 0.0510004 | 0.0422073 | 0.1061505 | M | 0.0087932 | M | Q / M | M | 8 |
| SmolLM2-360M-Instruct | lambada | 0.0276554 | 0.0343947 | 0.1205666 | B | 0.0067393 | B | Q / M | B | 8 |
| SmolLM2-360M-Instruct | wiki | 0.0282476 | 0.0279246 | 0.0645893 | M | 0.0003231 | M | Q / M | M | 12 |
| Qwen2.5-0.5B-Instruct | lambada | 0.0365152 | 0.0356648 | 0.0634844 | M | 0.0008504 | M | Q / M | M | 12 |
| Qwen2.5-0.5B-Instruct | wiki | 0.0273791 | 0.0297129 | 0.0586735 | B | 0.0023338 | B | Q / M | B | 12 |
| LFM2-350M-Extract | lambada | 0.4658463 | 0.5643746 | 0.6531622 | B | 0.0985282 | B | B / Q | B | 6 |
| LFM2-350M-Extract | wiki | 0.3691746 | 0.4020249 | 0.6311384 | B | 0.0328503 | B | B / Q | B | 8 |

The generic documented-imatrix rule prefers B when competing with M because its alphabetical tie-break favors B. The explicit i1 rule always picks M in the full menu. All six fixed producer priority orders, file-size rules and the pairwise decisions are available in the numerical records.

On Smol135/LAMBADA the dense excess of qeval's choice B was 0.0000995510222 nat, approximately 0.000000449 below the tolerance. At 16 bits the signed B minus M interval was [−0.00000777519, 0.00022291648]. This interval guarantees that M is within tolerance and includes both strict orderings. Choosing M raised mean word NLL from 2.57382 to 2.67256 and increased exact word hits from 24 to 25.

## Observed target NLL and whole-word hits

Each entry gives mean target-sequence NLL / number of whole words whose token sequence matches greedy prediction, out of 48.

| Checkpoint | Corpus | B | M | Q | Teacher | NLL minimum |
|---|---|---:|---:|---:|---:|:---:|
| SmolLM2-135M-Instruct | lambada | 2.57382 / 24 | 2.67256 / 25 | 2.58676 / 25 | 2.54029 / 25 | B |
| SmolLM2-135M-Instruct | wiki | 3.86889 / 18 | 3.85959 / 17 | 3.96160 / 17 | 3.81501 / 20 | M |
| SmolLM2-360M-Instruct | lambada | 1.83587 / 30 | 1.73997 / 29 | 2.08734 / 28 | 1.75109 / 31 | M |
| SmolLM2-360M-Instruct | wiki | 3.08709 / 18 | 3.05455 / 18 | 3.25738 / 18 | 3.08352 / 17 | M |
| Qwen2.5-0.5B-Instruct | lambada | 2.00029 / 26 | 2.02091 / 28 | 2.02656 / 27 | 1.90487 / 30 | B |
| Qwen2.5-0.5B-Instruct | wiki | 3.11844 / 15 | 3.15075 / 15 | 3.12362 / 18 | 3.11777 / 17 | B |
| LFM2-350M-Extract | lambada | 13.44775 / 1 | 13.57131 / 0 | 13.23045 / 0 | 13.72598 / 0 | Q |
| LFM2-350M-Extract | wiki | 9.77177 / 0 | 9.90936 / 2 | 9.56036 / 1 | 9.74755 / 3 | Q |

## Primary policy comparison

Average regret is the mean excess over the best candidate in the same checkpoint and corpus. Reported word hits count checkpoint/document decisions and repeat the same texts across checkpoints.

| Policy | Material errors | Within-budget releases | Mean regret | Mean word NLL | Total word hits / words |
|---|---:|---:|---:|---:|---:|
| Fixed B | 3 | 8 | 0.0012583 | 4.96299 | 132 / 384 |
| Fixed M | 4 | 8 | 0.0175565 | 4.99737 | 134 / 384 |
| Fixed Q | 8 | 8 | 0.0934139 | 4.97926 | 134 / 384 |
| Smallest file | 6 | 8 | 0.0372539 | 5.03285 | 134 / 384 |
| Largest file | 4 | 8 | 0.0572941 | 4.91114 | 133 / 384 |
| Documented imatrix | 3 | 8 | 0.0012583 | 4.96299 | 132 / 384 |
| Explicit i1 | 4 | 8 | 0.0175565 | 4.99737 | 134 / 384 |
| qeval-128 | 0 | 8 | 0.0000124 | 4.96034 | 133 / 384 |
| Stock full code | 0 | 8 | 0.0000000 | 4.97268 | 134 / 384 |
| Same-stop prefix midpoint | 0 | 8 | 0.0000000 | 4.97268 | 134 / 384 |
| Direct full certificate | 0 | 8 | 0.0000000 | 4.97268 | 134 / 384 |
| Progressive certificate | 0 | 8 | 0.0000000 | 4.97268 | 134 / 384 |

## Equal caps and observed query time

Each triple is billed once for teacher traffic. Direct and progressive queries use the same physical byte cap. Timings include measured local candidate input, qeval, preparation and the policy-specific physical read and computation.

| Checkpoint | Corpus | Progressive bytes | Direct bytes | Progressive s | Direct s |
|---|---|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | lambada | 4,792,940 | 4,792,940 | 7.395 | 3.346 |
| SmolLM2-135M-Instruct | wiki | 2,433,644 | 4,792,940 | 3.397 | 1.959 |
| SmolLM2-360M-Instruct | lambada | 2,433,644 | 4,792,940 | 3.254 | 1.906 |
| SmolLM2-360M-Instruct | wiki | 3,613,292 | 4,792,940 | 4.959 | 1.807 |
| Qwen2.5-0.5B-Instruct | lambada | 11,013,740 | 14,660,204 | 31.255 | 12.448 |
| Qwen2.5-0.5B-Instruct | wiki | 11,013,740 | 14,660,204 | 24.796 | 10.494 |
| LFM2-350M-Extract | lambada | 2,433,644 | 6,365,804 | 3.488 | 2.515 |
| LFM2-350M-Extract | wiki | 3,220,076 | 6,365,804 | 3.924 | 2.236 |
| Total | | 40,954,720 | 61,223,776 | 82.469 | 36.712 |

## Full registered denominators

The binary and short-window comparisons reuse the same releases and texts. Each row is a distinct billing scenario. Corrections require a material baseline error followed by a certified action within tolerance.

| Frame | Complete / registered | qeval errors | qeval errors corrected | Best fixed-order errors | Best fixed errors corrected | Bad certified releases | Abstentions |
|---|---:|---:|---:|---:|---:|---:|---:|
| primary triple | 8 / 8 | 0 | 0 | 3 | 3 | 0 | 0 |
| primary binary | 24 / 24 | 0 | 0 | 3 | 3 | 0 | 0 |
| secondary triple | 24 / 24 | 0 | 0 | 8 | 8 | 0 | 0 |
| secondary binary | 72 / 72 | 0 | 0 | 10 | 10 | 0 | 0 |

The fixed four-bit midpoint made one material error in eight primary triples and five in 24 secondary triples. The fixed six-bit midpoint made zero material errors on both frames. At its achieved stopping widths, the progressive policy's matched midpoint picked every dense winner on every frame. The 24 primary binary decisions and 72 secondary binary decisions are alternate queries on the same release menus.

[Raw-file digests](raw-index.json) · [Material, timing and production costs](costs.json) · [Independent replay](verify.py)
