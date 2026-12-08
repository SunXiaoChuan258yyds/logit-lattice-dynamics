# Integer-weight caches for the public Qwen3.5-4B panel

The first reproducible random cache occupies 243,836 bytes for 64 positions. An equally framed nearest-integer cache occupies 194,194 bytes. The existing effective native cache occupies 1,538,504 bytes and preserves the native logits needed by the scorer. Lossless preservation of all native words with the existing encoder occupies 2,616,901 bytes. Each physical count cache includes all 16 chunk frames and its integrity trailer. [Design frozen in commit 23e18e2](DESIGN.md) · [Physical receipts and hashes](archives.json) · [Exact-cache byte table](../../cross-evaluator/encoded.json).

## Estimator

A row has full candidate logits \(z\), scalar normalizer \(C\), and active native FP32 teacher probabilities \(p_j\). In the source, a native code contributes when its separate FP32 product and addition produce \(\ell_j>-16\). The native probability is the UCRT FP32 value of \(\exp(\ell_j)\). The original scalar loop finds the maximum of the full candidate, calls UCRT \(\mathrm{expf}\) at each rounded logit difference, accumulates in binary64 in vocabulary order, rounds the UCRT logarithm to FP32 and adds the maximum in FP32 to give \(C\). Source-extracted implementations of both loops use the same noncontracting compiler options as the native reference. Each computed normalizer is checked via the stored target NLL. [Pinned upstream routine](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/tools/perplexity/perplexity.cpp#L188-L247) · [Extraction and ABI](runtime.py).

Set \(h=(\max z+\min z)/2\), \(M=\sum_jp_j\), \(Q=310400\), and \(Y_j=\lfloor Qp_j\rfloor+B_j\) with independent \(B_j\) of mean \(f_j=Qp_j-\lfloor Qp_j\rfloor\). The physical reader computes the candidate-dependent loss
\[
   \widehat L(z)=M(C-h)-Q^{-1}\sum_jY_j(z_j-h).
\]
Its expectation is \(MC-\sum_jp_jz_j\). The common teacher entropy term cancels in each candidate comparison. Absolute native KLD and the other native diagnostics require additional reference information. Each reference row uses the genuine scalar scorer's binary32 summands and ordered binary64 accumulation. We average its resulting binary64 row values exactly as rational numbers. The official CLI can group rows in a different floating-point reduction order. The difference between the measured scalar contrast and the expected linear contrast is reported separately.

For a registered pair \(A,B\), let \(c_{ij}=(z_{Bij}-h_{Bi})-(z_{Aij}-h_{Ai})\), with \(N=64\). The conditional variance of the estimated mean contrast is
\[
   (NQ)^{-2}\sum_{i,j} f_{ij}(1-f_{ij})c_{ij}^{\,2}.
\]
Integer products and rational accumulation give the expected contrast, exact variance, physical contrasts and each realized contrast. The JSON keeps exact fractions for the expectation, variance, native scalar contrast, bias and the two physical contrasts. Decimal entries for individual writer draws are rounded for display. Root mean squared error relative to the machine equals the square root of variance plus squared machine bias. The independent-draw variance refers to ideal private coins. The public PCG64 seed reproduces the measured diagnostics.

Every observed active \(p_j\) is an integer multiple of \(2^{-47}\). As \(Q=2425\cdot2^7\), the Bernoulli threshold is an integer out of \(2^{40}\). For a given row, one raw PCG64 word is consumed per active vocabulary ID in ascending order even if the outcome is deterministic. The high 40 bits choose the upper count exactly when they fall below the threshold. The stream is seeded once by \([20261208,\mathrm{chunk},\mathrm{position}]\) and continued across all 128 draws. Nearest rounding breaks half-grid ties to even. A tied menu selects its first file and is also counted separately. Regret uses the absolute native mean contrast when the selected file is worse. One-sided threshold comparisons use the exact rational \(1/10000\).

## Physical format

Integers are little endian. Both files start with eight ASCII bytes QCOUNT01, a uint8 rounding-rule ID, uint32 \(Q\) and uint32 number of frames. The existing BPC1 chunk frame stores the vocabulary, chunk, row count, the 32-byte original object SHA-256, and uint32 position/target pairs. Each following row has a uint32 body length, uint64 exact row mass in units of \(2^{-47}\), uint32 positive count, uint8 representation tag, and DEFLATE payload (zlib wrapper, level 6). Tag 0 encodes ascending positive ID gaps and count values as interleaved unsigned base-128 varints, starting from previous ID \(-1\). Tag 1 shuffles the four uint32 count byte planes before compression. The writer chooses the shorter payload, preferring tag 0 at equality. The last 32 bytes are SHA-256 over every preceding byte. All 64 rows in both delivered caches selected tag 0. The reader recovers exact integer counts and exact total native mass using the file alone. [Writer and decoder](writer.py) · [Independent physical scoring command](score_archive.py).

## Reproduction

Run in this directory on the archived Windows x64 scalar environment with Python, NumPy and Zig 0.13. The writer requires the registered 64 raw packet bodies and their committed identities. The evaluator requires the original six FP32 forward array sets with manifests, and scalar native scores from the existing queue. Both commands authenticate their input files. The runtime paths are shared with the parent oracle. BLAS is limited to one thread.

~~~powershell
python writer.py
python verify.py
python evaluate.py --partial
python evaluate.py --wait
python verify.py --physical
~~~

The partial command records the then-completed files. Later candidate sets use a separately named partial receipt. The wait command reads the six score receipts when they all exist and generates results.json and RESULTS.md, without starting any model. Omitting --wait evaluates all six immediately. The standalone reader accepts one or more manifest/folder pairs and needs only the count cache, candidate arrays and the pinned native runtime. Its exact-fraction calculation is implemented separately from the batched evaluator.

~~~powershell
python score_archive.py stochastic.rwc --candidate <first-forward-manifest.json> <first-array-folder> --candidate <second-forward-manifest.json> <second-array-folder>
~~~

The initial partial receipt covers target, naive and target-B. The first complete pair's machine contrast is \(+0.000292364318\), its exact conditional standard deviation is \(0.000005065235\), and its 128-draw mean absolute error is \(0.000003582136\). Both physical results were reproduced as equal reduced fractions using only the count file and the candidate forward inputs. This supplementary workload reuses the 64 sampled positions. The worst-case theorem's larger row count, bounded-gauge class and fixed capacity describe a separate experiment. [Initial immutable three-file receipt](partial.json) · [Sampling protocol](../../cross-evaluator/PROTOCOL.md).

