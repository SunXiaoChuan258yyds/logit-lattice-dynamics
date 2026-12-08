# Independent menu and dense-KL checks

On `GUM_speech_austria`, all 15 binary menus pass at 0.0114 nat, while the artemis/importance/static triple fails. This holds with the original b13032 loss, ordinary dense KL on all 248,320 saved logits, and dense KL renormalized over the 248,070 effective vocabulary coordinates. In all three calculations this is the uniquely worst triple. These are post hoc checks on previously captured FP32 logits. [Scope fixed before the dense calculation](PLAN.md) · [All 15 values and per-action witnesses](dense-results.json)

| GUM scoring convention | Worst of 15 pairs, all six teachers possible | Worst of 20 triples, all six teachers possible | Worst pair inside original three-file offering and teacher cell |
|---|---:|---:|---:|
| Original native b13032 | 0.011032997336300730 | 0.012758860649504728 | 0.010029651530445539 |
| Dense, 248,320 coordinates | 0.010971135116641294 | 0.012761796851287692 | 0.010134552674531033 |
| Dense, 248,070 coordinates | 0.010971135387305793 | 0.012761797633969745 | 0.010134553450529810 |

The original cell contains control, rom and unsloth. At 0.0114, rom rules out artemis in favor of static, unsloth rules out static in favor of importance, and control rules out importance in favor of artemis. On the effective axis those excesses are 0.012761797634, 0.013528363715 and 0.014072614111 respectively. The 250 discarded coordinates carry between 9.91e-9 and 1.40e-8 probability across the six models on this prompt. All endpoints in the dense calculations refer to the given finite FP32 inputs normalized in binary64.

## Exact replay of the native panels

The nine ledgers contain 408 positions and 14,688 native binary64 losses. The 130 evaluation units are 24 GUM documents and their pool, plus 96 TinyLlama documents, eight batches and their pool. Decode every binary64 loss as its exact dyadic rational and average within the original unit. For a menu, assign each directed edge the largest eligible teacher's excess of its tail over its head. In descending edge-strength order, remove a candidate from consideration once it has an outgoing edge. The strength at which the last candidate is removed is the minimax menu risk. If a candidate survives every positive edge, the risk is zero. A failed menu has positive excess strictly greater than the tolerance for every offered action. All eligibility sets are recomputed when a menu shrinks.

All 4,680 entries of the unit-average score matrices matched the original integer tables. The results agreed exactly on both endpoints for 8,190 full-cell records and 2,600 role-disjoint three-against-three records. Of the 8,190 full-cell gaps, 22 were positive (eight GUM document cells, six TinyLlama document cells, and eight TinyLlama batch cells). Among the 2,600 restricted gaps, 3 were positive, 1,685 zero and 912 negative. At the registered 0.0001 tolerance, both counts of missed failures were zero. All 25 positive records had width at least 0.0002 nat. For each positive record a pair-passing threshold strictly inside the interval produced a directed three-cycle, with a teacher outside the entire failed menu on each edge. These records reuse the same three evaluation units.

Run `python -B -S check_ledgers.py` in this directory. The calculation uses the standard library, the nine adjacent ledgers and their manifests. It compares the resulting rationals with the original audit only after independently computing the inputs and menu thresholds. Rerunning checks the archived output. Its first run took 18.28 s wall time and 11.50 s process CPU. The nine compressed ledgers total 112,172 bytes (117,504 bytes after decompression). [All exact fractions by unit and cell](cell-endpoints.csv.gz) · [Ledger hashes, counts and cycle witnesses](ledger-check.json) · [Original registered procedure](../DESIGN.md)

## TinyLlama dense sensitivity

| Unit and eligible teacher set | Native worst binary | Native worst triple | Dense worst binary | Dense worst triple |
|---|---:|---:|---:|---:|
| Whole panel 02, six possible teachers | 0.07369664243536111 | 0.07436946669635704 | 0.07371741329390007 | 0.07420811225422846 |
| Document 71123, original three-teacher cell (mask 50) | 0.01463555150114797 | 0.01571181363964146 | 0.01478576254485560 | 0.01563321375651573 |
| Document 71123, six possible teachers | 0.01982887432490537 | 0.01571181363964146 | 0.01997525315827789 | 0.01563321375651573 |

Whole panel 02 averages 48 positions. Document 71123 occurs in panel 01 at zero-based rows 12–15 and averages four positions. With all six teachers possible on that document, a pair has higher minimax risk than every triple. The positive interval on that document requires restricting teacher eligibility. The numerical values 0.074 for the batch and 0.015 for the original document cell belong to the intersections of the respective native and dense intervals. They illustrate the reanalysis. Masks use the historical model indices with the lowest bit for the first file.

Within panel 02, none of its 12 individual documents has a higher-order interval in any teacher cell. At 0.074 the fixed panel-02 cell has a missed failure on 20 of the 4,095 equal-weight document subsets. The smallest witnesses use five documents. [Exact subset and leave-one-out analysis](POOLING.md)

## Inputs and reproduction

The dense calculation requires NumPy and the two local archives.

```console
python -B dense.py --gum PATH_TO_GUM_NPY_DIRECTORY --tiny-zip PATH_TO_ORIGINAL_TINY_ZIP
```

The first directory contains the six original 24 × 248,320 FP32 NPY files named for the GUM models. The model-file revisions, effective vocabulary and document order are recorded in the source study. Six forwards per document produced the archived predictions. This check uses the one next-token prediction at zero-based row 3. [Models and effective vocabulary](../../../../../../experiments/market_sources.json) · [Document manifest](../../../../../../results/market-corpus/panel.json) · [Original forward receipt](../../../../../../results/market-corpus/control.json)

The historical TinyLlama ZIP is `market-prospective-complete-a2fc7da75823.zip` (98,978,903,489 bytes). Its companion SHA-256 file records `7e5150ccd7f385298bd719efe4ce661a3a67e023599e340ca5c4cd53e4d92440`. On this run the independent check read the 12 relevant NPY members under `prospective/data/tiny-deployment/panel-01/` and `panel-02/`, verified ZIP CRC and hashed every selected member against the original raw index. [TinyLlama generation method and article frame](../../../../tiny-deployment/README.md) · [Historical file digests](../../../../tiny-deployment/raw-index.json)

The six GUM and twelve TinyLlama source files total 216,762,624 bytes. [Machine-readable results](dense-results.json) include each complete NPY's SHA-256, a second digest for the selected FP32 rows and both independently evaluated dense formulas. The maximum discrepancy between the two formulas was 7.55e-15 nat. The calculation used NumPy 2.2.6, took 25.52 s wall time and 19.61 s process CPU, and required zero new model forwards. The original native ledgers and the dense sensitivity remain separately reproducible.
