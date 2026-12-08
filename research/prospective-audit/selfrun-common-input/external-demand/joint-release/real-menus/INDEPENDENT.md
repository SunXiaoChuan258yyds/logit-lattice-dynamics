# Independent check of the seven-file release gates

On passage 147, accepting a candidate within 0.0078 nat of a comparator takes four distinguishable messages. Also requiring top-1 agreement to fall by at most 0.5 percentage points raises the minimum to seven. With Unsloth fixed as the comparator, the minima are two and four messages. These counts assume a hidden teacher and a reader who knows the passage and calibrated tables. The historical four-cell code for near-best file selection fails even the unrestricted binary KL gate here, although another four-cell partition works. [Registered design](DESIGN.md) · [Per-passage results](results.json)

For example, compare Bartowski Q4_K_M to Unsloth Q4_K_M on the 383 positions of passage 147. With eaddario Q4_K as teacher the KL increment is 0.000857678 nat, and the respective agreement counts are 341 and 345. The decline of 4/383 exceeds 0.5 percentage points. With eaddario Q4_K-B as teacher the KL increment is 0.001377888 nat and both counts are 345. Every admissible KL-only query shared by these two teachers gives the same answer. This directed comparison separates them once agreement is required. [Model identities](../../block-holdout/draw.json) · [Original passage-147 score rows](../../reachable-heads-dec/native-kld.npy.gz)

| Result | Any comparator | Unsloth comparator |
|---|---:|---:|
| Passage 147, minimum messages for KL / top / joint | 4 / 7 / 7 | 2 / 4 / 4 |
| Other 16 passages, joint requires more / same / fewer messages than KL | 11 / 5 / 0 | 6 / 10 / 0 |
| Common code across the 16, minimum for KL / top / joint | 7 / 7 / 7 | 6 / 6 / 6 |
| Common code across all 17, minimum for KL / top / joint | 7 / 7 / 7 | 6 / 6 / 6 |
| All 17, eligible queries / KL passes / joint passes | 3,570 / 2,401 / 1,787 | 510 / 348 / 232 |
| KL passes excluded by agreement | 614 | 116 |

The 510 fixed-comparator queries are a subset of the 3,570. These are exact retrospective counts over the specified tables and hypothetical queries. None of the 17 passages supplies a new observed deployment decision. [Design and eligibility](DESIGN.md)

The compact check reads all 43,855 original binary64 KL contributions from the compressed ledgers and computes their means as exact fractions. For each pair of teachers it compares their answers on every shared legal query. A separate vertex-coloring search assigns colors in order of first occurrence. It checks every reported edge, its concrete query witness, the minimum number of colors, the number of optimal partitions, the supplied coloring and the validity of the historical cells. Run `python -I -S -B independent_check.py`. [Independent verifier](independent_check.py)

The native replay verified the SHA-256 of each of the 119 actual FP32 arrays and regenerated every committed native teacher-word stream with the pinned b13032 writer. Both top-ID streams were checked on all 6,265 file-position pairs. On the first and last position of each passage, the recompiled native scorer reproduced each of the 1,666 teacher–candidate agreement flags and its corresponding binary64 KL value. The other KL contributions were read from the original hash-verified score ledger. To repeat the native replay on the capture machine with its archived arrays, NumPy and registered Zig installation, run `python -B independent_check.py --native`. [Stream commitments](tops.json) · [Pinned capture](capture.py)
