# The panel-02 failure first appears with five documents

Each of the 12 documents in TinyLlama panel 02 has equal worst-pair and worst-menu risk for every one of the 63 teacher cells. After the 12 document score tables are averaged equally, the cell consisting of IQ3_S, IQ3_XXS and Q3_K_S has worst-pair risk 0.07369664243536111 and worst-menu risk 0.07436946669635704. At the illustrative threshold 0.074 all 15 pairs therefore pass while the three-file offering (reference, IQ3_M, IQ3_XS) fails. The teacher is excluded anew from each menu. This computation uses the archived native b13032 values, averaged over four positions per document before making a single file choice for the specified pool. [Post hoc design](POOLING-PLAN.md) · [Exact fractions and file-level witnesses](pooling.json)

Write B for the worst binary risk and F for the worst risk over all offered menus. The middle column gives the common B and F for one document in this cell. The last two columns give B and F after removing that document from the full batch.

| Original ordinal | Article | Single document B = F | Remaining 11, B | Remaining 11, F |
|---:|---:|---:|---:|---:|
| 1 | 940123 | 0.094553922 | 0.069598171 | 0.069598171 |
| 2 | 21560 | 0.078022239 | 0.076466266 | 0.076466266 |
| 3 | 933937 | 0.019542714 | 0.077762586 | 0.077762586 |
| 4 | 529865 | 0.244560931 | 0.070129305 | 0.070129305 |
| 5 | 450827 | 0.066193385 | 0.073351946 | 0.076153149 |
| 6 | 9740 | 0.073338873 | 0.056115751 | 0.056115751 |
| 7 | 287740 | 0.043054087 | 0.076482329 | 0.077291043 |
| 8 | 122801 | 0.064271074 | 0.074553512 | 0.074826574 |
| 9 | 19830 | 0.063076955 | 0.077278117 | 0.077278117 |
| 10 | 21979 | 0.067270971 | 0.075219302 | 0.075219302 |
| 11 | 65789 | 0.022041610 | 0.076694431 | 0.076694431 |
| 12 | 300640 | 0.125227885 | 0.070926969 | 0.070926969 |

Five leave-one-out sets pass every pair, four also pass every menu, and removing article 450827 leaves the unique missed failure. In seven other sets a binary test already fails. Over all 4,095 equal-weight nonempty subsets, 20 have B ≤ 0.074 < F. The smallest require five documents.

| Documents | Subsets tested | All pairs pass | All menus pass | Missed failures |
|---:|---:|---:|---:|---:|
| 1 | 12 | 8 | 8 | 0 |
| 2 | 66 | 41 | 41 | 0 |
| 3 | 220 | 137 | 137 | 0 |
| 4 | 495 | 304 | 304 | 0 |
| 5 | 792 | 494 | 491 | 3 |
| 6 | 924 | 579 | 573 | 6 |
| 7 | 792 | 468 | 463 | 5 |
| 8 | 495 | 272 | 269 | 3 |
| 9 | 220 | 122 | 121 | 1 |
| 10 | 66 | 33 | 33 | 0 |
| 11 | 12 | 5 | 4 | 1 |
| 12 | 1 | 1 | 0 | 1 |

In the frozen lexicographic order of original panel ordinals, the first smallest witness is (2, 4, 7, 11, 12), article IDs 21560, 529865, 287740, 65789 and 300640. It has B = 0.07287492401356796 and F = 0.08087413220231997. For the three-file choice, IQ3_S prefers IQ3_M over the reference, IQ3_XXS prefers IQ3_XS over IQ3_M, and Q3_K_S prefers the reference over IQ3_XS, each by more than 0.074. The same fixed choice must cover the entire pool, so the relevant differences average before the best file is selected for each teacher.

Pooling can also erase an obstruction. For article 71123 in panel 01 and its original teacher cell (mask 50), B = 0.014635551501147967 and F = 0.015711813639641463. At 0.015 the isolated article therefore has a missed failure. On the whole panel 01, B = F = 0.10929640572490623 for the same cell. Over all 96 articles, B = F = 0.06681666324933020. In both cases a pair now fails. Following the original panel-02 cell (mask 52) instead, all 96 documents give B = F = 0.06624569938373136, so every menu passes at 0.074. No teacher cell has a positive higher-order interval on pooled panel 01 or the entire pooled corpus.

Run `python -B -S pooling.py` with the parent directory's native ledgers. Exact rational minimax calculations give B and F, and an independent strict-edge boolean test checks both fixed-threshold decisions on every subset. The 4,095 ordinal-tuples and rational endpoints in deterministic order hash to `70bc90f22d78b490fd142f0abc7fe76b58314cf64a2ee0964cb3fbe0ade713e3`. These regroupings describe one historical batch. The threshold and follow-up question were chosen after observing its complete-batch result.
