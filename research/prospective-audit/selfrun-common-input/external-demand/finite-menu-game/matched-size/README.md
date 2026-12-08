# Matching the number of positions in the training passage

Fitting the seven-teacher deterministic code to 32 positions of block 147 left its frozen reader at **0/16** passing test blocks. A reader given the complete test-block score table and the same fixed encoder passed **2/16** blocks. The original fit on all 383 positions gave 0/16 and 3/16, respectively. The test passages and their native scores are exactly the same in both comparisons.

| Fit and reader | Passing blocks at 0.0001 nat | Median block maximum, nat | Largest block maximum, nat |
|---|---:|---:|---:|
| 383 positions, frozen encoder and reader | 0/16 | 0.007052423 | 0.108698507 |
| 32 positions, frozen encoder and reader | 0/16 | 0.023104195 | 0.108698507 |
| 383 positions, frozen encoder with block-specific oracle reader | 3/16 | 0.001141996 | 0.022124954 |
| 32 positions, frozen encoder with block-specific oracle reader | 2/16 | 0.001486722 | 0.008726955 |
| Original 383-position encoder, reader refitted on 32 positions | 0/16 | 0.023104195 | 0.108698507 |

Four messages were necessary on the 32-position training frame. The optimal worst excesses for one, two and three messages were 0.079750399, 0.011520508 and 0.008486874 nat. All exceed 0.0001. Two four-cell partitions achieved exactly zero. Under the stated tie rule the selected cells were {April Bartowski, October Bartowski}, {naive, Unsloth}, {target}, and {target-B, target-U}. The original partition had grouped both Bartowski files with naive, isolated target-B and Unsloth, and paired target with target-U. The 32-position conditional oracle passed blocks 208 and 292; the 383-position conditional oracle passed blocks 62, 57 and 4. The two sets are disjoint. The two readers refitted on 32 positions had identical maximum excess on each evaluation block despite their different encoders.

The first positions of the eight four-position strata on block 147 were 401, 452, 520, 566, 617, 654, 682 and 738. Each mean uses the original native binary64 row scores and exact rational arithmetic. The fit enumerated all 877 set partitions; each evaluated block has 399 admissible teacher/menu inputs. The pass criterion concerns the maximum over all those inputs. The conditional oracle knows the actual new block's loss table and may choose the best action compatible with the frozen message.

This check was designed with the original transfer outcomes known. It equalizes position counts for one deterministic subsample of one training passage. The unchanged failure of the frozen reader shows that this specific 383-versus-32 discrepancy is unnecessary for the observed 0/16 result. Other training passages and position subsamples could yield other encodings and transfer outcomes.

Rebuild from the tracked ledgers using only the standard library:

```powershell
python -I -S fit_matched.py
python -I -S matched_transfer.py
python -I -S verify_matched.py
```

The design was committed at `a4eb163`; the fitted partition and its full action table were committed at `b9e8f75`. Exact per-block results, witness menus and relevant source digests are retained in `results.json`. A separate restricted-growth enumeration checked all 877 partitions and replayed 31,920 evaluation policy/input combinations, including the witnesses for all 80 block maxima.
