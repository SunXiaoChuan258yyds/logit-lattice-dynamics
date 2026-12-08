# When does a KL gate already guarantee agreement?

All 512 original teacher rows had a unique maximum. The retained supports ranged from 30 to 73,946 of 248,320 tokens. The equality endpoint of the mismatch floor cannot be attained by a strictly positive candidate on these rows. The KL excess price of changing a single top token ranged from 0.00000000638 to 0.69298 nat, with median 0.10414 nat. Even at these natural margins, passing the specified average KL gate alone guaranteed the agreement threshold in **0/96** block contrasts and **0/6** pooled contrasts if future score vectors can vary separately at each position. On the seven-weight and original decision panels we also found actual joint-gate conflicts. [Analysis design](DESIGN.md) · [Exact theorem including equality](proof.tex) · [Source of the row projection](SOURCES.md)

For a named comparator, let its number of matches be m and the number of scored positions be N. Violating the agreement threshold requires N−m+floor(0.005N)+1 wrong top tokens. Sum the cheapest such mismatch costs and subtract the comparator's total KL excess over the row optima. Dividing by N gives the infimum score degradation among all violating positive candidate distributions. A negative value means that this unrestricted class contains top-gate violations that even improve the comparator's average score. It does not assert that a specific available weight realizes the infimum.

| Measured frame | Minimum and maximum infimum degradation (nat/position) | Guarantees using the 0.0078 allowance | Guarantees using the observed candidate's own score change | Observed KL passes lost to top gate |
|---|---:|---:|---:|---:|
| 16 blocks, four menus and six distinct contrasts per block | −0.090286 to −0.013860 | 0/96 | 0/96 | 26 |
| Six fixed contrasts, pooled over 512 positions | −0.032967 to −0.027780 | 0/6 | 0/6 | 3 |

The continuous-score calculation evaluates softmax of each original FP32 candidate row in binary64 and the normalized exponential of the retained teacher log probabilities. Maximum absolute difference between these paired mathematical score changes and the pinned native KLD changes was 0.000000365 nat over the 96 block contrasts and 0.000000058 over the six pooled contrasts. All observed joint gate labels agreed. This measured numerical proximity is restricted to these eight files. The theorem is exact for its stated real-valued objective.

Run `python -I -S -B check.py` in this directory to reconstruct the table from the 512 hexadecimal row records, or `python -B measure.py` with the source arrays and NumPy to regenerate those records. [All rows](rows.json) · [Paired scores, infima and decisions](results.json)
