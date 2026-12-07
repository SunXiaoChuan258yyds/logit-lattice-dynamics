# Independent check of the exact top-128 permutation witnesses

This check covers collisions.py, sparse_replay.py and the original witnesses.json with SHA-256 7bb6f6802dc09267d224a5b80c0f1151eaa624083794a1bf0732ac95f3e8d38d. It covers the six registered cyclic variants and the unchanged-row fallback. The separate normalizer-adjustment search uses a different construction.

**Decision bound.** For each world \(w\), all 48 chosen alternative rows reproduce the same observed records as the original panel. Write \(C_{wa}\) for the mean cross-entropy for action \(a\). Teacher entropy cancels from \(R_{wa}=C_{wa}-\min_b C_{wb}\), so outward mean-cost endpoints \(l_{wa},u_{wa}\) yield
\[
 R_{wa}\ \ge\ \max(0,l_{wa}-\min_b u_{wb}).
\]
The minimum over actions of their worst exhibited world is a deterministic lower bound. Different actions may have different adverse worlds. For any fixed prior \(\pi\) on these worlds and any output lottery \(s\) based on the common observation,
\[
 \max_w \sum_a s_a R_{wa}
 \ \ge\ \sum_a s_a\sum_w\pi_w R_{wa}
 \ \ge\ \min_a\sum_w\pi_w R_{wa}.
\]
Thus any one displayed prior suffices for a lower bound on worst-case **expected** regret. No minimax attainment or optimality of the 1/32 grid is required. The argument presumes the observer cannot learn the hidden world via another channel; it establishes neither an error probability on text nor a lower bound for a decoder that may decline to choose. A positive result excludes a guaranteed forced material choice at the registered tolerance. A zero result is inconclusive. All alternatives are free FP32 teacher rows, with real candidate files; their production by the same transformer has not been established.

**All eight arithmetic summaries.** Treating every stored binary64 interval endpoint as an exact rational, the independent checker recomputed all 144 panel/world/action regret lower bounds, the eight deterministic minima and each nonzero lottery prior. No reported world component or deterministic/lottery summary exceeded its exact rational witness value. The least rational headroom over a nonzero floating-point prior lower bound was \(3.9986\times10^{-16}\) nat. Four of eight panels exclude every deterministic action and every fixed lottery at \(10^{-4}\) on these observed records. The remaining four supply a zero lower bound. This conclusion uses the actual recorded grid priors and denominators.

**Independent raw replay.** Chose the first listed nonzero main panel, SmolLM2-135M on LAMBADA. Verified the registered SHA of each source array, the qeval source and the 73,920-byte original packet. On each of the 48 rows the checker recomputed the strict tail, sorted source and target token indices independently and applied each recorded permutation. All 288 alternative row hashes and 1,540-byte physical records matched. Thirty-six row/world combinations contained a changed array. The function producing top IDs, FP32 log probabilities and FP32 tail mass was re-expressed from the pinned qeval implementation in PyTorch CPU 2.6.0, single threaded. The original teacher was also independently re-encoded 48 times.

All 864 alternative/action cross-entropies were independently enclosed using a decimal grid exponential, a 12th-order Taylor expansion on \([-1/32,1/32]\), accurately summed binary64 terms and a decimal logarithm. The grid uses 80 significant digits. On the verified \([-128,0]\) domain, the Taylor remainder is below \(10^{-27}\), the grid operand subtraction contributes less than \(2^{-45}\) in its exponential argument, and the exponential Horner chain, grid rounding and division stay within \(2^{-41}\) in normalized \(\ell_1\) probability error. An absolute allowance \(2^{-39}(1+\max_i|z_i|)\) covers the resulting log-normalizer and cross-entropy error. Every independent enclosure was strictly inside its stored interval, with minimum nesting margin \(6.6912\times10^{-10}\) nat. Sorting equal hidden logits or changing their destination ties can affect the physical qeval bytes, so this check verifies the actual encodings and all retained IDs. A permutation preserving the real normalizer alone would not establish the collision.

Run from this directory using the existing pinned CPU interpreter.

~~~powershell
& ../../../../qeval-env/Scripts/python.exe -B -X utf8 independent_check.py
~~~

The same checker with --rational-only needs only base Python and NumPy. It reads the original eight-panel JSON and does not run an inference or a new search.

## Revised tail-normalizer search

The separate normalizer.json has SHA-256 86c5767542a7ffa9bc9fd9bf3f1149d7a20356ac763b45bff0b5f85b05135cf3. The checker rebuilt all eight menu-specific world games in exact rational arithmetic, checking each ordered action pair, observed row count and the nonnegative integer prior summing to 4,096. All eight randomized lower bounds exceed 0.0001 nat. The smallest is 0.01848063682979255 on Qwen/WikiText. The least rational headroom over a reported deterministic or lottery lower bound is 1.1066e-15 nat. The newer search was specified after the first four positive cases were known.

SmolLM2-360M on LAMBADA had zero lower bounds in the original search. The shifted-tail construction gives 0.0712831892576231 nat for deterministic readers and 0.05143488635049787 for lotteries. All 48 original sparse records and 288 retained alternative records were physically re-emitted. There were 262 changed row/world arrays. The independent checker widened source floats to binary64, added the stored signed shift on the sorted destinations, rounded those coordinates to binary32, and recomputed both qeval bytes and full-vocabulary probabilities from each reconstructed vector. All recorded SHA-256 digests matched; all 864 independently computed cost intervals nested inside the author's endpoints, by at least 5.4033e-10 nat. An increase in the retained top log probability calls for increasing the common tail shift; this raises the partition and lowers that log probability. The theorem does not require monotone finite-precision search, since every retained candidate must pass the complete-byte check.

The normalized summarizer uses the actual number of rows and all ordered pairs of the recorded actions. For four and five actions those counts are 12 and 20, and the prior length must match. Eligibility uses a 0.001 exclusion collar below the 128th value. The adjustment is a JSON binary64-round-trippable scalar in [-0.00025,0.00025], added in binary64 before the explicit binary32 cast; the 1,540-byte observation still contains 128 int64 IDs, 128 binary32 log probabilities and one binary32 tail mass.

~~~powershell
& ../../../../qeval-env/Scripts/python.exe -B -X utf8 independent_check.py --normalizer
~~~
