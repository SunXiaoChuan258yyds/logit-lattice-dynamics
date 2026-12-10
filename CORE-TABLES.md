## Designed passages, two initial menus

| Family | Bits | KL winner | Midpoint | Matched qeval | Direct | Anchor | Separate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| smol135 | 4 | late | middle | middle | abstain | abstain | abstain |
| smol135 | 8 | late | late | middle | abstain | abstain | abstain |
| qwen05 | 4 | middle | middle | middle | abstain | abstain | abstain |
| qwen05 | 8 | middle | middle | middle | middle | middle | abstain |

## Designed passages, adequate choices over the complete census

| Family | Bits | Menus | Native bytes | Qeval bytes | Midpoint | Matched qeval | Direct | Anchor | Separate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| smol135 | 4 | 343 | 590544 | 590448 | 300 | 341 | 0 | 0 | 0 |
| smol135 | 8 | 343 | 1180368 | 1180272 | 343 | 341 | 277 | 277 | 0 |
| qwen05 | 4 | 125 | 1823952 | 1823952 | 108 | 125 | 0 | 0 | 0 |
| qwen05 | 8 | 125 | 3647184 | 3646992 | 125 | 125 | 96 | 96 | 0 |

## Zero-byte choices on the same census

| Family | Menus | Always early | Always middle | Always late |
| --- | --- | --- | --- | --- |
| smol135 | 343 | 102 | 46 | 195 |
| qwen05 | 125 | 115 | 10 | 0 |

## Natural passages, four primary menus

| Panel/family | KL winner | Midpoint 4 | Qeval 4 | Midpoint 8 | Qeval 8 | Direct / anchor / separate at 8 | Old winner excess (nat/position) | NLL winner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| panel1/smol135 | late | late | late | late | late | late / late / abstain | 0.000000 | middle |
| panel1/qwen05 | early | middle | early | early | early | abstain / abstain / abstain | 0.004120 | middle |
| panel2/smol135 | early | middle | early | early | early | abstain / abstain / abstain | 0.001158 | middle |
| panel2/qwen05 | early | early | early | early | early | early / early / abstain | 0.029180 | early |

## Certified menus after calibration

| Family | Bits | Menus | Packet + 0 files | Packet + 3 files | Packet + 6 files | Only measured, 0 / 3 / 6 files |
| --- | --- | --- | --- | --- | --- | --- |
| smol135 | 4 | 343 | 0 | 1 | 8 | 0 / 1 / 8 |
| smol135 | 8 | 343 | 277 | 283 | 295 | 0 / 1 / 8 |
| qwen05 | 4 | 125 | 0 | 1 | 8 | 0 / 1 / 8 |
| qwen05 | 8 | 125 | 96 | 103 | 120 | 0 / 1 / 8 |

## Pure physical records at matched prices

| Scope | Bits | Menus | Native direct | Sparse offset | Sparse AVX2 | Ideal top-K | Only native vs AVX2 | Only AVX2 vs native |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| census/smol135 | 4 | 343 | 0 | 52 | 232 | 245 | 0 | 232 |
| census/smol135 | 8 | 343 | 277 | 209 | 306 | 314 | 0 | 29 |
| panel1/smol135 | 4 | 1 | 0 | 0 | 1 | 1 | 0 | 1 |
| panel1/smol135 | 8 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| panel2/smol135 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| panel2/smol135 | 8 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| census/qwen05 | 4 | 125 | 0 | 109 | 117 | 121 | 0 | 117 |
| census/qwen05 | 8 | 125 | 96 | 121 | 125 | 125 | 0 | 29 |
| panel1/qwen05 | 4 | 1 | 0 | 0 | 1 | 1 | 0 | 1 |
| panel1/qwen05 | 8 | 1 | 0 | 1 | 1 | 1 | 0 | 1 |
| panel2/qwen05 | 4 | 1 | 0 | 1 | 1 | 1 | 0 | 1 |
| panel2/qwen05 | 8 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |

## Sparse AVX2 certificates on the fixed calibration schedule

| Family | Bits | 0 files | 1 file | 2 files | 3 files | 6 files |
| --- | --- | --- | --- | --- | --- | --- |
| smol135 | 4 | 232 | 232 | 238 | 244 | 270 |
| smol135 | 8 | 306 | 306 | 312 | 312 | 315 |
| qwen05 | 4 | 117 | 117 | 117 | 121 | 125 |
| qwen05 | 8 | 125 | 125 | 125 | 125 | 125 |

## Identical sparse bytes and forward-KL regret

| Scope | Bits | Menus | Excluded actions | All deterministic excluded | All randomized excluded | AVX2 abstentions without a deterministic witness |
| --- | --- | --- | --- | --- | --- | --- |
| census/smol135 | 4 | 343 | 690 | 4 | 4 | 107 |
| census/smol135 | 8 | 343 | 686 | 0 | 0 | 37 |
| panel1/smol135 | 4 | 1 | 2 | 0 | 0 | 0 |
| panel1/smol135 | 8 | 1 | 2 | 0 | 0 | 0 |
| panel2/smol135 | 4 | 1 | 2 | 0 | 0 | 1 |
| panel2/smol135 | 8 | 1 | 2 | 0 | 0 | 1 |
| census/qwen05 | 4 | 125 | 250 | 0 | 0 | 8 |
| census/qwen05 | 8 | 125 | 250 | 0 | 0 | 0 |
| panel1/qwen05 | 4 | 1 | 2 | 0 | 0 | 0 |
| panel1/qwen05 | 8 | 1 | 2 | 0 | 0 | 0 |
| panel2/qwen05 | 4 | 1 | 2 | 0 | 0 | 0 |
| panel2/qwen05 | 8 | 1 | 2 | 0 | 0 | 0 |

## Mixed physical record at the eight-bit ceiling

| Scope | Menus | Point adequate | Offset releases | AVX2 releases | Pure AVX2 releases | Mixed gains vs pure AVX2 | Mixed losses vs pure AVX2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| census/smol135 | 343 | 343 | 328 | 330 | 306 | 24 | 0 |
| panel1/smol135 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| panel2/smol135 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| census/qwen05 | 125 | 125 | 109 | 121 | 125 | 0 | 4 |
| panel1/qwen05 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| panel2/qwen05 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| Natural document/family scopes | 48 | 48 | 48 | 48 | 47 | 1 | 0 |

## Eight-bit storage with compact token IDs and the paid normalizer

| Family | Sparse kernel | Menus | Native scale | Native two fields | Sparse ID64 | Mixed ID64 scale | Mixed ID64 two fields | Sparse bitmap | Mixed bitmap scale | Mixed bitmap two fields |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| smol135 | offset | 343 | 277 | 286 | 209 | 328 | 330 | 335 | 330 | 337 |
| smol135 | avx2 | 343 | 277 | 286 | 306 | 330 | 330 | 337 | 337 | 337 |
| qwen05 | offset | 125 | 96 | 100 | 121 | 109 | 125 | 125 | 125 | 125 |
| qwen05 | avx2 | 125 | 96 | 100 | 125 | 121 | 125 | 125 | 125 | 125 |

## Registered transfer to nine feed-forward projection recipes

| Teacher | Source | Menus | Pure offset | Mixed offset | Pure AVX2 | Mixed AVX2 | Native |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lfm350 | python | 84 | 84 | 84 | 84 | 84 | 84 |
| lfm350 | rfc | 84 | 76 | 77 | 76 | 84 | 76 |
| smol360 | python | 84 | 84 | 76 | 84 | 78 | 57 |
| smol360 | rfc | 84 | 84 | 84 | 84 | 84 | 82 |

## Prospective publisher purchase on Gemma 3

| Panel | Triples | Native | Pure | Mixed | Native point errors | Pure point errors | Mixed point errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| early | 35 | 34 | 35 | 35 | 1 | 0 | 0 |
| late | 35 | 25 | 35 | 35 | 0 | 0 | 0 |

## Finite physical alternatives at the same cost on LFM RFC

| Winner to rival | Triples | Original lead | Alternative lead | Lottery lower, two worlds | Lottery lower, full cell | Mixed upper |
| --- | --- | --- | --- | --- | --- | --- |
| ddd-dug | 7 | 0.006090690 | 0.002076487 | 0.001548545 | 0.001560392 | 0.000000000 |
| ugd-udg | 1 | 0.007321186 | 0.000744444 | 0.000675733 | 0.000675733 | 0.000000000 |

## Gemma guaranteed services, median wall seconds across three actual repeats

| Panel/request | Service | Candidate forwards (s) | Reader incl fallback (s) | All-in (s) | Teacher calls |
| --- | --- | --- | --- | --- | --- |
| early/single | direct | 3.83 | 3.90 | 7.60 | 1 |
| early/single | pure | 3.83 | 5.26 | 8.42 | 0 |
| early/single | mixed | 3.83 | 7.47 | 10.56 | 0 |
| early/single | native | 3.83 | 7.13 | 10.21 | 0 |
| early/single | fp32 | 3.83 | 2.81 | 6.55 | 0 |
| early/batch | direct | 7.03 | 6.31 | 13.11 | 1 |
| early/batch | pure | 7.03 | 25.46 | 31.96 | 0 |
| early/batch | mixed | 7.03 | 36.36 | 43.39 | 0 |
| early/batch | native | 7.03 | 43.68 | 50.71 | 1 |
| early/batch | fp32 | 7.03 | 5.08 | 11.99 | 0 |
| late/single | direct | 2.66 | 3.70 | 6.36 | 1 |
| late/single | pure | 2.66 | 4.60 | 7.62 | 0 |
| late/single | mixed | 2.66 | 6.38 | 9.61 | 0 |
| late/single | native | 2.66 | 5.87 | 8.73 | 0 |
| late/single | fp32 | 2.66 | 2.36 | 5.28 | 0 |
| late/batch | direct | 6.96 | 6.01 | 13.32 | 1 |
| late/batch | pure | 6.96 | 21.61 | 29.30 | 0 |
| late/batch | mixed | 6.96 | 35.91 | 43.60 | 0 |
| late/batch | native | 6.96 | 39.74 | 46.56 | 1 |
| late/batch | fp32 | 6.96 | 4.87 | 11.92 | 0 |

## SQuAD, one question per title

| Family | Publisher | KL | First-token NLL | Full-answer NLL | EM (%) | F1 (%) |
| --- | --- | --- | --- | --- | --- | --- |
| smol360 | bartowski | 0.133783 | 7.403450 | 8.557967 | 0.000 | 7.546 |
| smol360 | mradermacher | 0.974476 | 10.347001 | 11.462127 | 0.000 | 1.353 |
| smol360 | quantfactory | 0.327278 | 7.535223 | 8.527932 | 4.167 | 9.331 |
| lfm350 | bartowski | 0.632376 | 11.662952 | 27.993776 | 0.000 | 1.407 |
| lfm350 | mradermacher | 0.545759 | 11.730620 | 28.946301 | 0.000 | 1.593 |
| lfm350 | quantfactory | 1.164609 | 11.772982 | 30.607052 | 0.000 | 0.000 |

Verified two shared-head results, 8 menus, 9 candidate identities, 2 precision and 9 rank controls.
## Fitted shared output heads on the LFM trunk

| Change | Rank | Matching RFC docs/6 | Matching off-fit docs/6 | RFC TV | Off-fit TV | Unequal target FP32 words |
| --- | --- | --- | --- | --- | --- | --- |
| ddd-dug | 12 | 6 | 0 | 0.009542 | 0.761837 | 0 |
| ugd-udg | 12 | 6 | 0 | 0.009660 | 0.804902 | 0 |

## Registered acquisition forecast, 12 documents and 48 pairs per library

| Reference | Pure | Mixed | Selected | Chronological | TP | FP | FN | TN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pythia | 47 | 48 | 48 | 47 | 1 | 2 | 0 | 9 |
| smol | 48 | 48 | 48 | 48 | 0 | 3 | 0 | 9 |

## Live four-pair services, sums of twelve per-document median seconds

| Reference | Direct | Pure | Selected | Mixed | Pure calls | Selected calls |
| --- | --- | --- | --- | --- | --- | --- |
| pythia | 9.8327 | 9.2193 | 9.2290 | 9.9303 | 1 | 0 |
| smol | 16.1218 | 13.7108 | 13.8621 | 14.2208 | 0 | 0 |

## Sharp fallback savings at observed paired single-menu tallies

| Frame | D | m | One-probe tally (mixed only, pure only, both, neither) | Batch | Sharp call savings | Measured | Pooled iid |
|---|---:|---:|---|---:|---:|---:|---:|
| pythia | 12 | 4 | 1,0,47,0 | 1 | [1/48, 1/48] | 1/48 | 0.020833 |
| pythia | 12 | 4 | 1,0,47,0 | 2 | [1/24, 1/24] | 1/24 | 0.041233 |
| pythia | 12 | 4 | 1,0,47,0 | 4 | [1/12, 1/12] | 1/12 | 0.080765 |
| smol | 12 | 4 | 0,0,48,0 | 1 | [0, 0] | 0 | 0.000000 |
| smol | 12 | 4 | 0,0,48,0 | 2 | [0, 0] | 0 | 0.000000 |
| smol | 12 | 4 | 0,0,48,0 | 4 | [0, 0] | 0 | 0.000000 |
| earlier-projection-panels | 4 | 84 | 8,6,322,0 | 1 | [1/168, 1/168] | 1/168 | 0.005952 |
| earlier-projection-panels | 4 | 84 | 8,6,322,0 | 2 | [5/498, 59/4648] | 51/4648 | 0.011657 |
| earlier-projection-panels | 4 | 84 | 8,6,322,0 | 84 | [-3/4, 3/4] | 0 | 0.088026 |
## Decision-only Gemma: median of three actual end-to-end timings (s)

| Panel/job | Direct | Pure/screen | Mixed/screen | Native/screen | Pure/full | Mixed/full | Native/full |
| --- | --- | --- | --- | --- | --- | --- | --- |
| early/batch | 17.093 | 16.365 | 20.293 | 58.508 | 35.476 | 46.183 | 56.728 |
| early/single | 8.097 | 6.550 | 6.693 | 6.696 | 8.860 | 11.887 | 10.459 |
| late/batch | 14.293 | 12.323 | 36.199 | 46.223 | 29.398 | 46.374 | 54.428 |
| late/single | 7.358 | 5.876 | 6.076 | 9.635 | 8.040 | 9.227 | 9.164 |

## Public Qwen3.5-4B actual packet bytes

| Corpus scope | original | lossless | canonical | service |
| --- | --- | --- | --- | --- |
| 16 x 4 positions | 31786752 | 2616901 | 1538504 | 3633636 |
| Chunk 147, 383 positions | 190219296 | 10819910 | 5999722 | 14496471 |

## Pilot/held-out first positive scan count

| Public source | Held-out full B | Held-out compact B | Raw pilot | Raw observed | Compressed pilot | Compressed observed |
| --- | --- | --- | --- | --- | --- | --- |
| eaddario/Qwen3.5-9B-GGUF | 290607 | 135852 | 36 | 27 | 9 | 3 |
| eaddario/granite-4.1-8b-GGUF | 190433 | 131427 | 132 | 30 | 6 | 6 |
| eaddario/gemma-4-26B-A4B-it-GGUF | 79950 | 66712 | 32 | 322 | 6 | 12 |
| eaddario/K2-Horizon-MoVA-36B-A4B-GGUF | 432401 | 220554 | 47 | 20 | 5 | 4 |
| ttindall/qwen4-35b-a3b-kld-study | 251397 | 151554 | 30 | 42 | 4 | 5 |
| devvexus/ms-kld-reference | 239517 | 126274 | 49 | 37 | 4 | 4 |

## External Flash-Next target scope

| Scope | Nats A minus B | Winner |
| --- | --- | --- |
| 40 selected | 0.0092110793 | B |
| 20,480 original | -0.0027877499 | A |

## Verified numerical bounds for future native two-file menus

| Model | Capacity bits per coordinate | Lower separation (nat/position) |
| --- | --- | --- |
| Two bounded logit levels | 9.391618 | 0.00029079 |
| Unrestricted future pair | 15.380473 | 0.00871210 |

## Native real candidates and estimated differences at 64 positions

| Target / control | KLD target | KLD control | Difference | Paired chunk 95% | Full-chunk target / control |
| --- | --- | --- | --- | --- | --- |
| target / naive | 0.01883098 | 0.01853862 | +0.00029236 | -0.00393636 / +0.00419909 | 0.02122141 / 0.02043070 |
| target-B / bartowski | 0.01108661 | 0.01451535 | -0.00342874 | -0.00759044 / +0.00088835 | 0.01096675 / 0.01727863 |
| target-U / unsloth | 0.01878986 | 0.02257843 | -0.00378857 | -0.01213520 / +0.00500166 | 0.02134893 / 0.01874296 |

## Local public workload timing with one writer and six candidates per batch

| Reference access | Format | Net-positive chunks | Median net seconds | Paired 95% |
| --- | --- | --- | --- | --- |
| separate | native | 0/16 | -0.262801 | -0.343350 / -0.175936 |
| separate | effective | 0/16 | -0.220342 | -0.251624 / -0.173501 |
| separate | service | 0/16 | -0.025709 | -0.029229 / -0.019052 |
| shared | native | 0/16 | -0.226355 | -0.302687 / -0.142914 |
| shared | effective | 0/16 | -0.188055 | -0.227423 / -0.155932 |
| shared | service | 0/16 | -0.012366 | -0.014638 / -0.008649 |

## Count-cache accuracy on the 64 registered public positions

| Matched files (A / B) | Writer | Archive B | Native A-B (nat) | Physical A-B (nat) | Conditional SD (nat) | Mean absolute error (nat) | Realizations | Strict flips / ties / regret > 0.0001 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| target / naive | stochastic | 243836 | +0.000292364 | +0.000292378 | 5.065e-06 | 3.582e-06 | 128 | 0 / 0 / 0 |
| target / naive | nearest | 194194 | +0.000292364 | +0.000246969 | n/a | 4.540e-05 | 1 | 0 / 0 / 0 |
| target / naive | exact native | 1538504 | +0.000292364 | +0.000292364 | n/a | 0 | 1 | 0 / 0 / 0 |
| target-B / bartowski | stochastic | 243836 | -0.003428745 | -0.003427967 | 4.789e-06 | 3.825e-06 | 128 | 0 / 0 / 0 |
| target-B / bartowski | nearest | 194194 | -0.003428745 | -0.003460395 | n/a | 3.165e-05 | 1 | 0 / 0 / 0 |
| target-B / bartowski | exact native | 1538504 | -0.003428745 | -0.003428745 | n/a | 0 | 1 | 0 / 0 / 0 |
| target-U / unsloth | stochastic | 243836 | -0.003788573 | -0.003788407 | 5.022e-06 | 4.036e-06 | 128 | 0 / 0 / 0 |
| target-U / unsloth | nearest | 194194 | -0.003788573 | -0.003856242 | n/a | 6.767e-05 | 1 | 0 / 0 / 0 |
| target-U / unsloth | exact native | 1538504 | -0.003788573 | -0.003788573 | n/a | 0 | 1 | 0 / 0 / 0 |

## Fixed archive capacity for bounded future two-file menus at 0.0001 nat expected excess

| Writer | Capacity | Bits, 147838 rows | Bits / vocabulary coordinate | Certificate |
| --- | --- | --- | --- | --- |
| deterministic | necessary | 344776919155 | 9.39161771 | bounded native packing |
| deterministic | sufficient | 587387576192 | 16.00025774 | literal rows including both FP32 header fields |
| private randomized | necessary | 3682455183 | 0.10030895 | binary signs, rounded corpus means |
| private randomized | sufficient | 106496581680 | 2.90093428 | rounded integer weights, excess < 0.000099645 |

## Complete ttindall archive, three documented executions of two files and conditional scan costs

| Representation | Lossless B | Effective B | Saved % | Payback scans (compressed input) | Payback scans (raw input) | Net B at 1 shared scan | Net B at 2 scans | Keep and scan 3 times B | Convert compressed, scan 3 times B | Net B at 3 scans | Convert raw, scan 3 times B | Net B at 3 scans, raw input |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| registered NKARCH1 | 665913799 | 371879241 | 44.1550 | 4 | 45 | -743758482 | -449723924 | 1997741397 | 2153430763 | -155689366 | 14152245784 | -12154504387 |
| Zstd 3, native | 884672945 | 494188895 | 44.1388 | 4 | 34 | -988377790 | -597893740 | 2654018835 | 2861428525 | -207409690 | 14641484400 | -11987465565 |
| Zstd 3, planes | 1040106988 | 617310225 | 40.6494 | 4 | 32 | -1234620450 | -811823687 | 3120320964 | 3509347888 | -389026924 | 15133969720 | -12013648756 |
| smallest per class + one tag B | 665913800 | 371879242 | 44.1550 | 4 | 45 | -743758484 | -449723926 | 1997741400 | 2153430768 | -155689368 | 14152245788 | -12154504388 |

## Same-session crossover and three request groupings, median saved ms (positive blocks / 16)

| Position frame | Implementation vs reference | Request grouping | First purchase | Paired new minus legacy | First transient | Returning transient | Returning prepaid | Two batches, purchase |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| distributed | legacy vs raw reader | one_batch | -4.455 (0/16) | n/a | n/a | n/a | n/a | n/a |
| distributed | new vs direct view | one_batch | +4.489 (16/16) | +9.452 (16/16) | n/a | n/a | n/a | n/a |
| distributed | legacy vs raw reader | six_singletons | -8.717 (0/16) | n/a | n/a | n/a | n/a | n/a |
| distributed | new vs direct view | six_singletons | +7.496 (16/16) | +17.147 (16/16) | n/a | n/a | n/a | n/a |
| within | legacy vs raw reader | one_batch | -3.166 (0/16) | n/a | n/a | n/a | n/a | n/a |
| within | new vs direct view | one_batch | +4.753 (16/16) | +7.794 (16/16) | n/a | n/a | n/a | n/a |
| within | legacy vs raw reader | six_singletons | -5.820 (1/16) | n/a | n/a | n/a | n/a | n/a |
| within | new vs direct view | six_singletons | +8.921 (14/16) | +12.356 (16/16) | n/a | n/a | n/a | n/a |
| distributed | new vs faster direct | one_batch | +4.405 (16/16) | n/a | +7.694 (16/16) | +7.915 (16/16) | +14.733 (16/16) | +19.747 (16/16) |
| distributed | new vs faster direct | three_pairs | +6.411 (15/16) | n/a | -5.965 (1/16) | -4.976 (0/16) | +15.696 (16/16) | +22.900 (16/16) |
| distributed | new vs faster direct | six_singletons | +7.434 (14/16) | n/a | -26.016 (0/16) | -30.594 (0/16) | +17.802 (16/16) | +25.394 (16/16) |
| within | new vs faster direct | one_batch | +4.770 (15/16) | n/a | +8.182 (16/16) | +7.705 (16/16) | +14.072 (16/16) | +18.847 (16/16) |
| within | new vs faster direct | three_pairs | +6.486 (15/16) | n/a | -0.825 (5/16) | -1.071 (4/16) | +14.627 (16/16) | +20.457 (16/16) |
| within | new vs faster direct | six_singletons | +8.861 (13/16) | n/a | -18.683 (0/16) | -14.972 (0/16) | +17.437 (16/16) | +25.687 (15/16) |

## Two hard caps per source, realized choice and contrast error across 128 writes

| Source | Requests | Cap B | Writer | Measured B, min-max | Nearest fallback / 128 | Pooled flips / 128 each | Pooled MAE nat (Qwen target / B / U) | Document flips / draws | Document MAE range, nat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen | 3 pooled | 243836 | ordered 18-bit IDs | 243736-243736 | n/a | 37 / 0 / 0 | 0.00052990 / 0.00050350 / 0.00059465 | n/a | n/a |
| Qwen | 3 pooled | 243836 | categorical histogram | 222473-223842 | n/a | 0 / 0 / 0 | 0.00003793 / 0.00003724 / 0.00004739 | n/a | n/a |
| Qwen | 3 pooled | 243836 | stochastic, else nearest | 194194-243836 | 102 | 0 / 0 / 0 | 0.00003686 / 0.00002612 / 0.00005468 | n/a | n/a |
| Qwen | 3 pooled | 194194 | ordered 18-bit IDs | 194008-194008 | n/a | 38 / 0 / 0 | 0.00062983 / 0.00058922 / 0.00068581 | n/a | n/a |
| Qwen | 3 pooled | 194194 | categorical histogram | 161625-162915 | n/a | 0 / 0 / 0 | 0.00005779 / 0.00005745 / 0.00006666 | n/a | n/a |
| Qwen | 3 pooled | 194194 | stochastic, else nearest | 194194-194194 | 128 | 0 / 0 / 0 | 0.00004540 / 0.00003165 / 0.00006767 | n/a | n/a |
| Flash | 1 pooled + 10 documents | 62336 | ordered 18-bit IDs | 62248-62248 | n/a | 0 | 0.00083097 | 38/1280 | 0.00097696-0.00445231 |
| Flash | 1 pooled + 10 documents | 62336 | categorical histogram | 57131-58061 | n/a | 0 | 0.00003864 | 0/1280 | 0.00003854-0.00025753 |
| Flash | 1 pooled + 10 documents | 62336 | stochastic, else nearest | 44601-62336 | 112 | 0 | 0.00024377 | 0/1280 | 0.00000541-0.00238680 |
| Flash | 1 pooled + 10 documents | 44601 | ordered 18-bit IDs | 44528-44528 | n/a | 0 | 0.00097978 | 48/1280 | 0.00111908-0.00559971 |
| Flash | 1 pooled + 10 documents | 44601 | categorical histogram | 40153-40917 | n/a | 0 | 0.00005085 | 0/1280 | 0.00006775-0.00037399 |
| Flash | 1 pooled + 10 documents | 44601 | stochastic, else nearest | 44601-44601 | 128 | 0 | 0.00027800 | 0/1280 | 0.00000600-0.00272185 |

## Writer-coin 95% decisions on fixed requests and three menus from one new write (A minus B, nat)

| Scope | Reader | Rate or first message | Charged B (Qwen / Flash for panel) | Family size | Requests | Strict | Excess < 0.0001 | Contain native G | Native G | Interval lower | Interval upper | Selected file |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 Qwen + 11 Flash | coordinate rounding, vocabulary mean | first | 243840 / 62340 | 14 | 14 | 14 | 14 | 14 | n/a | n/a | n/a | n/a |
| 3 Qwen + 11 Flash | coordinate rounding, vocabulary mean | first | 243840 / 62340 | 28 | 14 | 14 | 14 | 14 | n/a | n/a | n/a | n/a |
| 3 Qwen + 11 Flash | coordinate rounding, midranges | first | 243840 / 62340 | 28 | 14 | 14 | 14 | 14 | n/a | n/a | n/a | n/a |
| 3 Qwen + 11 Flash | histogram, stratified Hoeffding | 310400 | 223056 / 57388 | 128 | 14 | 12 | 12 | 14 | n/a | n/a | n/a | n/a |
| 3 Qwen + 11 Flash | histogram, empirical Bernstein | 310400 | 223056 / 57388 | 128 | 14 | 13 | 14 | 14 | n/a | n/a | n/a | n/a |
| 3 Qwen + 11 Flash | histogram, stratified Hoeffding | 155200 | 162241 / 40434 | 128 | 14 | 11 | 11 | 14 | n/a | n/a | n/a | n/a |
| 3 Qwen + 11 Flash | histogram, empirical Bernstein | 155200 | 162241 / 40434 | 128 | 14 | 12 | 13 | 14 | n/a | n/a | n/a | n/a |
| target/naive | same new 383-row archive | 310400 | 917536 | 14 | 1 | 1 | 1 | 1 | +0.000790703851 | 0.000730035724425152 | 0.000857217477074411 | B |
| target-B/bartowski | same new 383-row archive | 310400 | 917536 | 14 | 1 | 1 | 1 | 1 | -0.006311882028 | -0.006366958631716434 | -0.006251543532055143 | A |
| target-U/unsloth | same new 383-row archive | 310400 | 917536 | 14 | 1 | 1 | 1 | 1 | +0.002605973505 | 0.002543619625792361 | 0.002673722357586074 | B |

## A fixed six-file catalogue, all post-read submenus, and independent checks of bounded storage

| Evidence | Scope | Cases | Intervals covering G | Strict | Excess <= 0.0001 | Native-best | Conditions and measurements |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Theorem | bounded native operation | fixed hidden catalogue of M >= 2 | n/a | n/a | n/a | n/a | Worst-case public-coin bits Theta(min(NV, log2(M)/gamma^2)), V=248320, 1<=N<=300000000, 0<gamma<=1 |
| Theorem check | constructed 8-file catalogue | 255 | n/a | n/a | n/a | 255 | Sixteen native row scores over two real-width rows, all nonempty subsets |
| Theorem check | finite parameter combinations | 225 | n/a | n/a | n/a | n/a | Integer rounding and saturation checks across the stated finite range |
| Single 383-row cache | 15 pair intervals | 15 | 15 | 15 | n/a | 15 | One 95% family over every fixed pair of the six registered candidate files |
| Closest pair | target/target-U | 1 | 1 | 1 | n/a | 1 | Native -0.000127527227 nat, interval [-0.000161753830, -0.000093044410] (rounded) |
| Single 383-row cache | all nontrivial | 57 | n/a | 57 | 57 | 57 | Maximum measured excess 0.000000000 nat |
| Single 383-row cache | size 1 | 6 | n/a | 6 | 6 | 6 | Singleton, zero excess by definition |
| Single 383-row cache | size 2 | 15 | n/a | 15 | 15 | 15 | Maximum measured excess 0.000000000 nat |
| Single 383-row cache | size 3 | 20 | n/a | 20 | 20 | 20 | Maximum measured excess 0.000000000 nat |
| Single 383-row cache | size 4 | 15 | n/a | 15 | 15 | 15 | Maximum measured excess 0.000000000 nat |
| Single 383-row cache | size 5 | 6 | n/a | 6 | 6 | 6 | Maximum measured excess 0.000000000 nat |
| Single 383-row cache | size 6 | 1 | n/a | 1 | 1 | 1 | Maximum measured excess 0.000000000 nat |

## One October file acquired after sealing, Bartowski minus Unsloth over 383 positions, 97.5% intervals

| Decision rule | Archive B | Archive SHA prefix | Prediction commit | Point G, nat | Native G, nat | Interval lower | Interval upper | Contains G | Strict winner | Released or baseline file | Realized excess, nat | Probability scope or baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary count message | 917536 | 82c41b300b20 | bd063547a777 | -0.001637788204 | -0.001637625750 | -0.001682310671362054 | -0.001593265737127485 | True | A | A | 0.0 | Joint 95% requires menu independence from old coins after earlier answers were seen |
| secondary count message | 918776 | ab76855dcd65 | bd063547a777 | -0.001637329714 | -0.001637625750 | -0.001681852181327586 | -0.001592807247093017 | True | A | A | 0.0 | 97.5% conditional on pre-draw history under independent new coins |
| public_full_corpus | n/a | n/a | bd063547a777 | -0.004961 | -0.001637625750 | n/a | n/a | n/a | n/a | A | 0.0 | October QuantDiff means on its own corpus |
| larger_weight | n/a | n/a | bd063547a777 | n/a | -0.001637625750 | n/a | n/a | n/a | n/a | A | 0.0 | Fixed larger-GGUF rule |

## Expected and deterministic regret on seven actual quantizations, fixed block 147

| Possible messages | Deterministic minimax excess (nat) | Public-coin minimax interval midpoint (nat) | Interval width (nat) |
| --- | --- | --- | --- |
| 1 | 0.0275104467011 | 0.0141958869826 | 2.52e-14 |
| 2 | 0.000829978575246 | 0.000565557295779 | 6.7e-15 |
| 3 | 0.000226461839674 | 0.000158877394592 | 9.85e-15 |
| 4 | 0 | 0 | 0 |

## Proper menus pass and the complete menu fails on a shared two-dimensional output

| Candidates | Native vocabulary | Passing proper nonempty menus | Worst proper-menu excess (nat) | Full-menu excess (nat) |
| --- | --- | --- | --- | --- |
| 3 | 3 | 6 | 0.0000666737 | 0.0001333207 |
| 5 | 5 | 30 | 0.0000894489 | 0.0001105517 |
| 7 | 7 | 126 | 0.0000948347 | 0.0001052450 |
| 5 | 248320 | 30 | 0.0000894010 | 0.0001104950 |

## Public model rankings and fixed-position decisions on sixteen unvisited blocks

| Policy | Exact winners out of 64 | Mean native excess (nat) |
| --- | --- | --- |
| Public corpus | 53 | 0.002555191 |
| Older 32-position pilot | 53 | 0.002555191 |
| Larger file | 21 | 0.006120700 |
| One literal row | 37 | 0.003230368 |
| Complete rows at actual cap | 43 | 0.003282072 |
| Sixteen exact rows | 55 | 0.000214586 |
| Certified coordinate counts | 64 | 0.000000000 |
| Complete local rows | 64 | 0.000000000 |
| Certified categorical counts (secondary) | 63 | 0.000007533 |

## Two actual service sessions per run on four blocks, six counterbalanced orders

| Scoring service | Teacher bytes read | Candidate bytes read | Median wall s | Median CPU s |
| --- | --- | --- | --- | --- |
| Certified count reader | 1255052 | 1144263168 | 3.232 | 3.219 |
| Literal native KLD | 127141888 | 1144263168 | 2.869 | 2.820 |
| Stored active native KLD | 36128400 | 1144263168 | 2.827 | 2.797 |

## One hidden model identity must serve all non-self menus on a new block

| Block | Frozen decoder worst excess | Old cells with oracle decoder | Minimum local messages | Minimum with head known |
| --- | --- | --- | --- | --- |
| 82 | 0.084946820 | 0.005519268 | 3 | 2 |
| 328 | 0.007738199 | 0.000955448 | 4 | 2 |
| 156 | 0.009039824 | 0.000612608 | 4 | 2 |
| 96 | 0.108698507 | 0.022124954 | 5 | 2 |
| 78 | 0.003193066 | 0.000359066 | 6 | 3 |
| 208 | 0.012528234 | 0.001503440 | 4 | 2 |
| 192 | 0.015531798 | 0.001618505 | 4 | 2 |
| 301 | 0.003175707 | 0.002293810 | 5 | 2 |
| 62 | 0.004097240 | 0.000022245 | 4 | 2 |
| 180 | 0.005847843 | 0.000310802 | 5 | 2 |
| 24 | 0.011037341 | 0.003355446 | 6 | 3 |
| 57 | 0.005135434 | 0.000000000 | 3 | 2 |
| 21 | 0.017177977 | 0.003036459 | 5 | 2 |
| 292 | 0.006366646 | 0.000954709 | 3 | 2 |
| 314 | 0.002800999 | 0.001328543 | 5 | 3 |
| 4 | 0.005402671 | 0.000000000 | 3 | 2 |
| All sixteen | — | — | 7 | 3 |
| All seventeen | — | — | 7 | 3 |

## One fixed file chosen for the entire first sample, retrospective pooling

| Contrast (first minus second) | Published choice | Pooled native winner | Signed cache mean | Native mean | Averaged simultaneous bounds: positions fixed | Survey SE over blocks |
| --- | --- | --- | --- | --- | --- | --- |
| target/naive | target | target | -0.000096404 | -0.000093508 | -0.000298795 … +0.000105987 | 0.003126789 |
| target-B/bartowski | target-B | target-B | -0.010538131 | -0.010538511 | -0.010735808 … -0.010340454 | 0.002448058 |
| target-U/unsloth | target-U | target-U | -0.003630572 | -0.003630016 | -0.003838871 … -0.003422273 | 0.001462187 |
| oct-bartowski/unsloth | oct-bartowski | unsloth | +0.000321311 | +0.000321435 | +0.000166583 … +0.000476040 | 0.005224902 |
| oct-bartowski/i1 | oct-bartowski | unsloth | -0.003167983 | -0.003168694 | -0.003331065 … -0.003004902 | 0.004369459 |
| unsloth/i1 | oct-bartowski | unsloth | -0.003489294 | -0.003490129 | -0.003651305 … -0.003327284 | 0.002605343 |

## Two-metric release decisions on 512 recorded WikiText positions, retrospective external tolerances

| Candidate / reference | Native KLD degradation (nat) | Top-1 degradation (percentage points) | KL certificate | Joint certificate | Native joint truth |
| --- | --- | --- | --- | --- | --- |
| target/naive | -0.0000935 | +3.1250 | pass | fail | fail |
| target-B/bartowski | -0.0105385 | +0.9766 | pass | fail | fail |
| target-U/unsloth | -0.0036300 | +1.7578 | pass | fail | fail |
| oct-bartowski/unsloth | +0.0003214 | -1.9531 | pass | pass | pass |
| oct-bartowski/i1 | -0.0031687 | -2.5391 | pass | pass | pass |
| unsloth/i1 | -0.0034901 | -0.5859 | pass | pass | pass |

## Frozen deployments on an independent thirty-two-block sample

| One file for every block | Mean native KLD (nat) | Regret to best fixed | Mean regret to local best | Worst expected local regret |
| --- | --- | --- | --- | --- |
| oct-bartowski | 0.023960707 | 0.000000000 | 0.001236521 | 0.018938937 |
| unsloth | 0.036316896 | 0.012356190 | 0.013592711 | 0.305610844 |
| i1 | 0.036347117 | 0.012386411 | 0.013622932 | 0.104574539 |
| frozen lottery | 0.035887860 | 0.011927153 | 0.013163674 | 0.182574373 |

## Buying a paid probe before full reference scans, compared to observing the first required scan

| Reference | Starting inventory | Scans | Probe | Action | Paid rows | Paid bytes | Gain over wait (B) | Regret to informed oracle (B) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| devvexus | native | 14 | certificate | convert | 8 | 4235348 | 15626284420 | 4235348 |
| devvexus | native | 14 | mean32 | convert | 32 | 16154900 | 15614364868 | 16154900 |
| devvexus | native | 3 | certificate | convert | 8 | 4235348 | 15626284420 | 4235348 |
| devvexus | native | 3 | mean32 | convert | 32 | 16154900 | 15614364868 | 16154900 |
| devvexus | indexed | 14 | certificate | convert | 256 | 8814275 | 470542639 | 8814275 |
| devvexus | indexed | 14 | mean32 | convert | 32 | 1650642 | 477706272 | 1650642 |
| devvexus | indexed | 3 | certificate | wait | 256 | 8814275 | -8814275 | 387194987 |
| devvexus | indexed | 3 | mean32 | convert | 32 | 1650642 | 376730070 | 1650642 |
| devvexus | build-index | 14 | certificate | convert | 256 | 9206032 | 470150882 | 9206032 |
| devvexus | build-index | 14 | mean32 | convert | 32 | 2042399 | 477314515 | 2042399 |
| devvexus | build-index | 3 | certificate | wait | 256 | 9206032 | -9206032 | 387586744 |
| devvexus | build-index | 3 | mean32 | convert | 32 | 2042399 | 376338313 | 2042399 |
| devvexus | full-with-native-probes | 14 | mean32 | convert | 32 | 16154900 | 463202014 | 16154900 |
| devvexus | full-with-native-probes | 3 | mean32 | convert | 32 | 16154900 | 362225812 | 16154900 |
| ttindall | indexed | 3 | certificate | wait | 256 | 7012527 | -7012527 | 223202402 |
| ttindall | indexed | 3 | mean32 | retain | 32 | 1621016 | -1621016 | 217810891 |
| ttindall | indexed | 2 | certificate | wait | 256 | 7012527 | -7012527 | 7012527 |
| ttindall | indexed | 2 | mean32 | retain | 32 | 1621016 | -1621016 | 1621016 |
| ttindall | build-index | 3 | certificate | wait | 256 | 7318604 | -7318604 | 223508479 |
| ttindall | build-index | 3 | mean32 | retain | 32 | 1927093 | -1927093 | 218116968 |
| ttindall | build-index | 2 | certificate | wait | 256 | 7318604 | -7318604 | 7318604 |
| ttindall | build-index | 2 | mean32 | retain | 32 | 1927093 | -1927093 | 1927093 |

## Minimum teacher messages for exact binary release gates on seven unmodified files

| Allowed reference | Calibrated texts | KL tolerance only | Agreement only | Both criteria |
| --- | --- | --- | --- | --- |
| any | 383 positions, block 147 | 4 | 7 | 7 |
| any | One code for all 17 passages | 7 | 7 | 7 |
| named_unsloth | 383 positions, block 147 | 2 | 4 | 4 |
| named_unsloth | One code for all 17 passages | 6 | 6 | 6 |

## External neutral quality table under the printed marginal standard errors

| File set | KL allowance | Python pass / fail / open | German Wikipedia | German Kubernetes |
| --- | --- | --- | --- | --- |
| full_table | unknown_correlation | 1 / 13 / 1 | 1 / 13 / 1 | 1 / 13 / 1 |
| full_table | zero_correlation | 2 / 13 / 0 | 1 / 13 / 1 | 2 / 13 / 0 |
| full_table | fixed_0.0078 | 2 / 13 / 0 | 2 / 13 / 0 | 1 / 13 / 1 |
| excluding_publisher_reported_over_ram | unknown_correlation | 0 / 13 / 1 | 0 / 13 / 1 | 0 / 13 / 1 |
| excluding_publisher_reported_over_ram | zero_correlation | 1 / 13 / 0 | 0 / 13 / 1 | 1 / 13 / 0 |
| excluding_publisher_reported_over_ram | fixed_0.0078 | 1 / 13 / 0 | 1 / 13 / 0 | 0 / 13 / 1 |

## Deterministic natural-catalogue census on native scores, including zero outcomes

| Files / corpus | Unit | Scope | Units | Positive units | Positive roles | Roles tested | Roles crossing 0.0001 nat | Largest positive width (nat) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-0.8B, GUM | document | All eligible menus | 24 | 1 | 8 | 1512 | 0 | 0.00272921 |
| Qwen3.5-0.8B, GUM | document | Disjoint 3 teachers / 3 files | 24 | 1 | 1 | 480 | 0 | 0.00272921 |
| Qwen3.5-0.8B, GUM | pooled | All eligible menus | 1 | 0 | 0 | 63 | 0 | 0.00000000 |
| Qwen3.5-0.8B, GUM | pooled | Disjoint 3 teachers / 3 files | 1 | 0 | 0 | 20 | 0 | 0.00000000 |
| TinyLlama, SimpleWiki | document | All eligible menus | 96 | 1 | 6 | 6048 | 0 | 0.00107626 |
| TinyLlama, SimpleWiki | document | Disjoint 3 teachers / 3 files | 96 | 1 | 1 | 1920 | 0 | 0.00107626 |
| TinyLlama, SimpleWiki | batch | All eligible menus | 8 | 1 | 8 | 504 | 0 | 0.00067282 |
| TinyLlama, SimpleWiki | batch | Disjoint 3 teachers / 3 files | 8 | 1 | 1 | 160 | 0 | 0.00067282 |
| TinyLlama, SimpleWiki | pooled | All eligible menus | 1 | 0 | 0 | 63 | 0 | 0.00000000 |
| TinyLlama, SimpleWiki | pooled | Disjoint 3 teachers / 3 files | 1 | 0 | 0 | 20 | 0 | 0.00000000 |
| Gemma, 7 quantizations | position | All eligible menus | 24 | 0 | 0 | 3048 | 0 | 0.00000000 |
| Gemma, 7 quantizations | position | Disjoint 3 teachers / 3 files | 24 | 0 | 0 | 3360 | 0 | 0.00000000 |
| Gemma, 7 quantizations | document | All eligible menus | 12 | 1 | 2 | 1524 | 0 | 0.00470753 |
| Gemma, 7 quantizations | document | Disjoint 3 teachers / 3 files | 12 | 1 | 1 | 1680 | 0 | 0.00470753 |
| Gemma, 7 quantizations | batch | All eligible menus | 2 | 0 | 0 | 254 | 0 | 0.00000000 |
| Gemma, 7 quantizations | batch | Disjoint 3 teachers / 3 files | 2 | 0 | 0 | 280 | 0 | 0.00000000 |
| Gemma, 7 quantizations | pooled | All eligible menus | 1 | 0 | 0 | 127 | 0 | 0.00000000 |
| Gemma, 7 quantizations | pooled | Disjoint 3 teachers / 3 files | 1 | 0 | 0 | 140 | 0 | 0.00000000 |
| Gemma, 8 teachers / 7 quantizations | position | All eligible menus | 24 | 1 | 8 | 6120 | 0 | 0.01482384 |
| Gemma, 8 teachers / 7 quantizations | position | Disjoint 3 teachers / 3 files | 24 | 1 | 1 | 8400 | 0 | 0.01482384 |
| Gemma, 8 teachers / 7 quantizations | document | All eligible menus | 12 | 1 | 6 | 3060 | 0 | 0.00470753 |
| Gemma, 8 teachers / 7 quantizations | document | Disjoint 3 teachers / 3 files | 12 | 1 | 2 | 4200 | 0 | 0.00470753 |
| Gemma, 8 teachers / 7 quantizations | batch | All eligible menus | 2 | 0 | 0 | 510 | 0 | 0.00000000 |
| Gemma, 8 teachers / 7 quantizations | batch | Disjoint 3 teachers / 3 files | 2 | 0 | 0 | 700 | 0 | 0.00000000 |
| Gemma, 8 teachers / 7 quantizations | pooled | All eligible menus | 1 | 0 | 0 | 255 | 0 | 0.00000000 |
| Gemma, 8 teachers / 7 quantizations | pooled | Disjoint 3 teachers / 3 files | 1 | 0 | 0 | 350 | 0 | 0.00000000 |
| Gemma, 8 shared files | position | All eligible menus | 24 | 1 | 8 | 6120 | 0 | 0.00005970 |
| Gemma, 8 shared files | position | Disjoint 3 teachers / 3 files | 24 | 2 | 2 | 13440 | 0 | 0.01482384 |
| Gemma, 8 shared files | document | All eligible menus | 12 | 1 | 6 | 3060 | 0 | 0.00470753 |
| Gemma, 8 shared files | document | Disjoint 3 teachers / 3 files | 12 | 1 | 2 | 6720 | 0 | 0.00470753 |
| Gemma, 8 shared files | batch | All eligible menus | 2 | 0 | 0 | 510 | 0 | 0.00000000 |
| Gemma, 8 shared files | batch | Disjoint 3 teachers / 3 files | 2 | 0 | 0 | 1120 | 0 | 0.00000000 |
| Gemma, 8 shared files | pooled | All eligible menus | 1 | 0 | 0 | 255 | 0 | 0.00000000 |
| Gemma, 8 shared files | pooled | Disjoint 3 teachers / 3 files | 1 | 0 | 0 | 560 | 0 | 0.00000000 |

## GUM discovery and locked SimpleWiki transfer for the same three teachers at 0.0114 nat

| Unit | Action scope | Units | Positive intervals | Crossings at 0.0114 | Pure worst pair | Pure triple / worst menu | Mixed worst pair | Mixed triple |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GUM discovery | Fixed three | 1 | 1 | 1 | 0.0100296515 | 0.0127588606 | 0.0057743697 | 0.0068543447 |
| SimpleWiki documents | Fixed three | 24 | 0 | 0 | per unit | per unit | — | — |
| SimpleWiki pooled | Fixed three | 1 | 0 | 0 | 0.0240613647 | 0.0240613647 | 0.0155739378 | 0.0155739378 |
| SimpleWiki positions | Fixed three | 96 | 0 | 0 | per unit | per unit | — | — |
| GUM discovery | Whole six | 1 | 1 | 1 | 0.0100296515 | 0.0127588606 | — | — |
| SimpleWiki documents | Whole six | 24 | 0 | 0 | per unit | per unit | — | — |
| SimpleWiki pooled | Whole six | 1 | 0 | 0 | 0.0240613647 | 0.0240613647 | — | — |
| SimpleWiki positions | Whole six | 96 | 0 | 0 | per unit | per unit | — | — |

## Pythia MMLU four-choice KL: unknown identity and fixed 12B reference

| Teacher | Aggregation | Tests | Whole-catalogue positive | Any restricted positive | Whole crossing 0.0001 | Worst pair (nat) | Worst menu (nat) | All seven candidates, fixed choice |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Unidentified model | question | 13002 | 113 | 533 | 0 | — | — | — |
| Unidentified model | subject | 57 | 0 | 0 | 0 | — | — | — |
| Unidentified model | test | 1 | 0 | 0 | 0 | — | — | — |
| Unidentified model | moral_scenarios example | 1 | 1 | 1 | 0 | 0.1122231115 | 0.1518623003 | — |
| Known 12B, unknown workload | 57 subject states | 1 | 0 | 0 | 0 | 0.5199667886 | 0.5199667886 | 0.0179200149 (6.9b) |
| Known 12B, unknown workload | 13002 question states | 1 | 0 | 0 | 0 | 1.9482623108 | 1.9482623108 | 0.1963672752 (6.9b) |

## FLE published known-reference KL on three corpora, with joint printed-cell rounding

| Catalogue | Files | Nonempty menus | Tolerance (nat) | Menus passing every pair | Printed witnesses at tolerance | Printed witnesses at any tolerance | Triples checked | Triples feasible under rounding at any tolerance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All advertised files | 16 | 65535 | 0.0078 | 30719 | 0 | 0 | 560 | 0 |
| All advertised files | 16 | 65535 | 0.0001 | 10079 | 0 | 0 | 560 | 0 |
| Files at most 120 decimal GB | 15 | 32767 | 0.0078 | 15359 | 0 | 0 | 455 | 0 |
| Files at most 120 decimal GB | 15 | 32767 | 0.0001 | 5039 | 0 | 0 | 455 | 0 |

