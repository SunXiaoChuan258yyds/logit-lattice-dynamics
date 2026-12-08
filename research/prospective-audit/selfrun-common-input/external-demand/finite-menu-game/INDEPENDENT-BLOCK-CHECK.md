# Independent check of the sixteen WikiText blocks

The native ledger contains 512 positions, eight candidates and twelve binary64 fields per candidate. I decoded the gzip payload and took exact rational means of the returned KLD field over the 32 registered positions per block. I reconstructed both actions from the signed point contrasts, their interval endpoints, the physical file sizes and the public choice. I checked all 16 coordinate messages and all 48 categorical files against their checksums. All 16 highest-rate categorical files fit their respective coordinate file budgets.

| Policy | Native minima reached | Point minima reached | Strict certificates | Switches from public |
|---|---:|---:|---:|---:|
| Public corpus choice | 53/64 | — | — | 0 |
| Coordinate counts | 64/64 | 64/64 | 63/64 | 11 |
| Compressed categorical counts | 63/64 | 64/64 | 62/64 | 10 |

The sole categorical miss was the April target/naive menu on block 314. The point estimate selected naive, but the switch rule retained target. The native excess was 0.000482105065774684 nat per position. Both families of selected intervals covered all 96 native contrasts. Coordinate switches improved six blocks, tied ten and reduced mean excess by 0.002555190797169517 nat. The 64 menus share sixteen sampled blocks. The categorical design was fixed after the main outcomes became known.

For the hidden-teacher game, I decoded 18,767 binary64 scores from the old block and 25,088 from the sixteen new ledgers. I rebuilt the four-class decoder from the old means and evaluated its 399 eligible teacher/menu inputs per block. Its worst excess met the 0.0001 threshold on 0/16 blocks. The median and maximum were 0.007052422703474439 and 0.1086985071462224 nat. With the same encoder and a decoder fitted separately to each complete new table, 3/16 blocks passed.

For each of the 21 unordered teacher pairs I searched all admissible two-action menus on all sixteen blocks. For each pair let $w_{tu}$ be the smallest $1/g_t+1/g_u$ over strict reversals, where the positive gaps are the absolute differences of the two exact native means. Every pair had a witness. With a common six-message encoder, every fixed coin realization merges at least one pair. On its witness, masses proportional to $1/g_t,1/g_u$ charge the same weighted loss whichever of the two actions is selected. Normalizing over the 42 endpoints gives $1/\sum_{t<u}w_{tu}=0.0004095283921958701$ nat of worst-input expected excess, including with shared randomness. This concerns an encoder fixed across passages, a decoder given the passage and menu, and a teacher identity hidden from that decoder. Publicly naming the teacher removes the identity transmission cost. Access to complete new loss tables is a distinct assumption.

The independent implementation used Python's standard library. It recomputed decisions from the saved pair estimates and endpoints and checked the physical first writes. It used recorded native outputs, without repeating model inference or deriving each estimator from candidate logits. No later block or second-archive result enters these calculations.

## October purchase on the same sixteen blocks

I separately rebuilt the three-file excess matrix from the original compressed native rows. Solving the equalities for the registered support and normalizing gives probabilities 0.035924377734, 0.472641970977 and 0.491433651290 for Bartowski, Unsloth and i1. Of all sixteen block constraints, exactly blocks 82, 96 and 156 attain the worst expected excess of 0.013247771024 nat. The dual weights on those blocks are respectively 0.309814891928, 0.124582357051 and 0.565602751021. They are positive, sum to one, and give each of the three pure files exactly the same expected excess. All primal and dual checks used exact rationals.

The equal-block mean of Bartowski minus Unsloth loss is 0.000321435410 nat. The largest block difference is 0.078866963202 on block 96, and the smallest is −0.016143179788 on block 82. Shifting mass from 96 to 82 therefore reduces the mean by at most 0.095010142990 nat per unit of total variation, and attains that rate until block 96 is exhausted. A shift of 0.003383169418 (0.33831694%) brings the mean to zero. A shift of 0.002330650215 brings it to 0.0001 nat. Both are feasible from the initial mass of 1/16. This is a sharp sensitivity calculation on the original sixteen-point support.
