# The exact LFM2 article count

The registered width order certifies the selected layer-01 file after **35 of 48 articles** at tolerance $10^{-4}$ nat/token. The following post hoc lower bound shows that 35 is also necessary on this realized panel, both with the probability packet alone and with both that packet and the normalized BF16 point reader's input. Each article opens all four original FP32 teacher rows. The candidate library has 16 files. Unopened teacher rows may be independently completed with arbitrary finite FP32 logits.

| Integer quantity | Numerator over $D=192\cdot2^{40}$ | Mean nats/token |
| --- | ---: | ---: |
| Smallest possible upper bound from the recorded relaxation against layer 00 after 34 reads | 114932923455 | +0.0005444316924 |
| Largest upper bound over all 15 rivals at the exhibited 35 reads | −127233116437 | −0.0006026971109 |
| Attained worst-case excess lower bound after any 34 reads, probability packet | 113490717483 | +0.0005376000326 |
| Attained worst-case excess lower bound after any 34 reads, both packets | 113394458175 | +0.0005371440569 |

## Sufficient set

For rival $s$, the archived upper contribution for article $c$ is $U_{cs}$ before opening and $V_{cs}$ afterwards. Put $g_{cs}=U_{cs}-V_{cs}\geq0$. Each certificate from these recorded bounds must satisfy $\sum_{c\in S}g_{cs}\geq\sum_cU_{cs}-D/10000$ for every rival. Against layer 00, the top 34 reductions leave an upper bound of 114932923455. Against all 15 rivals the top 35 for that same rival suffice, as recorded in `exact.json`. This solves the integer covering problem by one necessary constraint and a feasible set for every constraint.

## Necessary set size

For each original row keep all logits at or above its 512th largest value. On the other coordinates, sort by the rival-minus-choice candidate logit difference. Fill the largest coefficients with FP32 logits just below the head boundary, up to the original tail's total exponential mass. Allocate the residual to succeeding coordinates with progressively smaller FP32 values and set the remaining coordinates to a finite floor. The small menu of cap offsets in `lfm_exact.py` supplies alternative finite FP32 vectors. Acceptance requires recomputing the full physical packet. For the two-packet claim, it additionally requires identical token IDs, head ordering and BF16 words in the point packet. An approximate normalization step only proposes the alternative. Both packet and score checks run on the resulting FP32 bytes.

There are 195 archived alternatives for 192 rows. Every strict packet matched and every row has an alternative matching both packets. The selected feasible lower bound uses a concentrated alternative on all 192 rows for each information set. These are synthetic hidden rows. The counterexample class permits an independently chosen row per position.

Let $a_c$ be the sum of the four original lower enclosures for the layer-01 excess over layer 00. Let $b_c$ sum the best verified lower enclosure for each of these four positions, including the original. An arbitrary set $S$ of read articles admits a hidden panel with excess at least

$$
\frac{1}{D}\left(\sum_ca_c+\sum_{c\notin S}(b_c-a_c)\right).
$$

For $|S|\leq34$, the second sum is at least the sum of the 14 smallest nonnegative article increments. The last two rows of the table are the resulting attainable lower bounds. Their exact integer comparisons with $D/10000$ are strict. All 15 other candidates lose by more than $10^{-4}$ on the original teacher, which remains consistent with every transcript. Hence every sound certificate on the original panel must certify layer 01, and every set of at most 34 reads has a compatible counterexample to that choice. This also covers adaptive readers along their realized original path. The registered stopping rule, its original prediction failure, and the frozen 35-vs-43 fixed/random comparison are as reported in the earlier study.

## Reproduction

From the repository root, `python reproduce.py --market-only --output reproduced-market` verifies the compact integer evidence and writes `reproduced-market/market/lfm-exact.json`. For just this certificate, run `python -B research/verification-cost/lfm-exact/verify.py`. The byte-level check uses the earlier `transfer-research.zip`. The measured environment was Python 3.10.10 and NumPy 2.2.6. Both raw commands check the archive and the three NPY/payload hashes, then load the teacher, layer 01 and layer 00 into memory.

```sh
python -B research/verification-cost/lfm-exact/lfm_exact.py --archive "/path/to/transfer-research.zip"
python -B research/verification-cost/lfm-exact/verify.py --archive "/path/to/transfer-research.zip"
```

Omit the archive argument on both commands to rebuild and check the compact integer result. `concentrated.csv` supplies the offset, row hash, physical packet hashes and directed score enclosures. `verify.py` reconstructs each full alternative and compares the original and alternative packet bytes directly. It independently calculates the 512 probability floors of each alternative by 64-digit decimal exponential summation. Its raw receipt is `verified.json`.
