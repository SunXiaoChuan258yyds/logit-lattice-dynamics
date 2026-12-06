# Finite-precision audit of the signed reference packet

This note covers the 3,076-byte writer and reader in `experiments/paired_reference.py`, and the equal-weight ranking evaluator in `experiments/transfer_packets.py`. It distinguishes the population of the sampler, its sampling uncertainty, the exact softmax of the stored native logits, and rounding in the reader.

## What the inverse CDF actually samples

Let \(v_j\ge0\) be a row of finite binary64 weights with positive total. Put \(G=2^{53}\), \(u=G^{-1}\). The code forms the binary64 running sums \(T_j\), divides each by \(T_V\) to obtain the stored thresholds \(F_j\), and uses a right-sided search. Set \(F_0=0\). For a uniform word on \(0,\ldots,G-1\), the exact mass at ID \(j\) is
\[
 s_j=\frac{c_j}{G},\qquad
 c_j=\lceil GF_j\rceil-\lceil GF_{j-1}\rceil .
\]
Indeed the selected words satisfy \(GF_{j-1}\le k<GF_j\). The integer difference handles zero weights, repeated thresholds and endpoints exactly. Multiplication of a binary64 threshold by \(2^{53}\) is exact, and the ceiling fits in int64. NumPy 2.2.6 constructs the binary64 variate from the high 53 bits of a PCG64 word. The randomized coverage statement uses independent uniform words. The 32 archived deterministic seed labels permit replay and empirical comparisons. [NumPy conversion](https://github.com/numpy/numpy/blob/v2.2.6/numpy/random/_common.pxd#L59-L60) · [PCG64 output](https://github.com/numpy/numpy/blob/v2.2.6/numpy/random/_pcg64.pyx#L37-L38) · [Right-sided search](https://numpy.org/doc/2.2/reference/generated/numpy.searchsorted.html)

The following bound works without the native row. Assume ordinary binary64 round-to-nearest arithmetic, gradual underflow, and finite running sums. With \(\nu_j=v_j/\sum_i v_i\),
\[
 {\rm TV}(s,\nu)\le\eta_V=\min\left\{1,(V-1)\left(\frac{u}{1-u}+2u\right)\right\}.
\]
To prove the bound, define \(\widetilde v_j=T_j-T_{j-1}\) in exact arithmetic. Each local sum error has absolute value at most \(uT_V/(1-u)\). The first addition is exact. Subnormal results of nonnegative binary64 addition are exact because the operands lie on the smallest subnormal grid. Thus \(\|\widetilde v-v\|_1\le(V-1)uT_V/(1-u)\). For two nonnegative vectors, division by their respective positive totals changes TV by at most their unnormalized \(\ell_1\) distance divided by the first total. This follows by adding and subtracting \(v/T_V\) and using \(|T_V-\sum v|\le\|\widetilde v-v\|_1\). The remaining two errors affect each interior cumulative probability by at most \(u\) for division and less than \(u\) for gridding. Passing from cumulative probabilities to increments costs at most the sum of the absolute interior cumulative errors in TV, since the endpoints agree. These three bounds give the claim. Here \(\eta_{65536}<2.183\cdot10^{-11}\) and \(\eta_{248077}<8.263\cdot10^{-11}\).

For an exact stress case, take the weights \((1/2,2^{-54},\ldots,2^{-54},1/2)\) with \(m\) small entries. Each addition after \(1/2\) rounds to \(1/2\) by ties-to-even. The entire middle block has zero sampling probability. The TV discrepancy is exactly \(m/(2^{54}+m)\), or \(1.37709288415\cdot10^{-11}\) at \(m=248075\). A fixed allowance of \(2\cdot10^{-13}\) cannot serve as a dimension-free, single-side TV estimate.

## Deterministic offset for one signed row

Use the actual decoded binary64 center \(a\), packet float32 radius \(t'\), and the integer counts \(c^\pm\) for the two writer CDFs. For any fixed binary64 reader contrast \(d\), before numerical evaluation of the dot product, the exact mean under the word model is \(b^\top d\), where
\[
 b_j=a_j+t'(c_j^+-c_j^-)/G .
\]
This also covers \(t'=0\), with the correction identically zero. For the target \(p_*=\mathrm{softmax}(z_{\rm native})\), compute outward bounds \(E_1\ge\|b-p_*\|_1\), \(E_0\ge|\sum a_j-1|\). With \(R=\max d-\min d\) and \(h=(\max d+\min d)/2\),
\[
 |(b-p_*)^\top d|\le \tfrac{R}2 E_1+|h|E_0 .
\]
The term in \(h\) matters when the decoded center is normalized in floating point. The mass of the signed correction is zero whenever both word distributions sum to one. For the numerical target \(p_{\rm num}=\exp(\mathrm{normalized}(z))\), replace \(p_*\) by \(p_{\rm num}\) in \(E_1\) and 1 by \(\sum p_{\rm num}\) in \(E_0\).

A second bound separates the effects of the quantized radius and each CDF. Form the actually computed binary64 subtraction \(r=\mathrm{fl}(p_{\rm num}-a)\), its positive and negative parts \(v^\pm\), and their exact totals \(S_\pm\). For \(S_\pm>0\), if \(\eta_\pm\) bound the TV errors of the two word distributions, then
\[
 \|b-p_{\rm num}\|_1\le
 \|a+r-p_{\rm num}\|_1 + |t'-S_+|+|t'-S_-|
                   +2t'(\eta_++\eta_-).
\]
The first and the two total errors are dyadic quantities that admit exact rational or outward arithmetic. The inequality follows by adding and subtracting \(t'v^\pm/S_\pm\) separately on the two sides. It allows unequal signed masses. If the writer suppresses a one-sided residual and writes zero radius, use \(b=a\) directly. For a true native-softmax target add an enclosure of \(\|p_{\rm num}-p_*\|_1\), or use the first formula with the counts. A bound based solely on half an FP32 spacing of \(t'\) covers only its final rounding operation. A bound measured at write time must be published in a manifest with its row, implementation and data provenance, or included in the charged packet layout, if the recipient needs it.

Using \(d=\ell_{B,\rm num}-\ell_{A,\rm num}\) in exact arithmetic on decoded candidate values, let \(e_A,e_B\) enclose each candidate's pointwise log-softmax error against its native logits. Since \(p_*\) has unit total, add \(e_A+e_B\) to the preceding bias bound. The term does not require another factor of \(t'\). For independent IDs on the two sides and independent draws across rows, the two-sided radius for \(K\) prespecified contrasts with row weights \(w_r\ge0,\ \sum w_r=1\), row sample counts \(L_r\), and family error \(\delta\) is
\[
 \sqrt{\log(2K/\delta)\sum_r w_r^2(t'_rR_r)^2/L_r}
 + \sum_r w_r\left(\tfrac{R_r}2 E_{1r}+|h_r|E_{0r}+e_{Ar}+e_{Br}\right)
 +\epsilon_{\rm eval}.
\]
Apply Hoeffding individually to the \(2L_r\) independent signed terms of width \(w_rt'_rR_r/L_r\), then take the union bound. Shared packets across candidates are permitted. Use outward upper values for \(R_r,|h_r|\), the square root and final radius. The statement is conditional on these finite rows and candidates being fixed independently of the packet draws. Candidate adaptation after seeing the bytes needs a separate argument.

For the binary64 reader evaluation, \(\epsilon_{\rm eval}\) can be computed by an interval reevaluation of the two displayed means from the bytes. A looser arithmetic bound under round-to-nearest elementary operations, no overflow or subnormal intermediate error and \(ku<1\), is \(\gamma_k (B_A+B_B)\), where \(\gamma_k=ku/(1-ku)\), \(k=V+\max_r L_r+N+10\) for \(N\) rows and the linear equal-weight readout, and
\[
 B_m=\sum_r w_r\left(\sum_j a_{rj}|\ell_{mrj}|+
                        2t'_r\max_j|\ell_{mrj}|\right).
\]
Expansion of every floating sum, product and division gives a relative factor \(1+\theta_k\), \(|\theta_k|\le\gamma_k\), on each absolute contribution. A dot product has at most \(V\) rounding factors on one term, including its product. The contrast, sample averaging, multiplication by \(t'\), combining with the center dot product, position averaging and final subtraction all fit in the stated budget. This bound permits either serial or pairwise summation and IEEE fused multiply-add. The input log probabilities are held fixed at this step. For nonuniform row weights include their rounding if they are represented approximately. When comparing to the archive's separate entropy-containing numerical truth, its two target-score evaluations can be enclosed independently; the teacher entropy cancels algebraically in the target contrast. A fixed \(10^{-11}\) additive constant has no such guarantee for arbitrary vocabularies, scales or BLAS implementations. Independent native-logit and packet-only intervals are preferable when the coarse arithmetic bound determines a decision.

## Independent witnesses

`tests/transfer_packet_audit.py` recovers the word counts, interval-encloses their TV errors against the exact normalized dyadic inputs, rebuilds the primary seed-0 bytes of every codec, and directly encloses \(E_1,E_0\). For native FP32 logits it verifies an interval for each true exponential using a positive degree-18 Taylor polynomial on \([0,1]\), a remainder bounded by \(3/19!\), reciprocal and repeated squaring. Binary-tree sums and subsequent elementary operations are rounded outward. A 60-digit correctly rounded decimal logarithm encloses the partition function for the first two candidate columns. A separate 75-digit decimal calculation checks the Taylor implementation on a short synthetic row. These checks do not need a claimed maximum libm error for NumPy exp or log. [Python decimal logarithm](https://docs.python.org/3/library/decimal.html#decimal.Decimal.ln)

The table gives upper bounds rounded upward over the three positions named in each row. The CDF column gives an enclosing interval for the negative-side TV at the position shown in parentheses. All original seed-0 bytes matched the stored row slice across all codecs for each of these six positions.

| Panel, method | Zero-based positions | Maximum \(E_1\) | Maximum \(E_0\) | Negative-side TV at witness |
|---|---|---:|---:|---:|
| LFM, sparse residual | 0, 95, 191 | \(6.311\cdot10^{-9}\) | \(2.887\cdot10^{-15}\) | \([1.2731,1.2763]\cdot10^{-12}\) (191) |
| LFM, shared Q4 | 0, 95, 191 | \(2.250\cdot10^{-8}\) | \(3.109\cdot10^{-15}\) | \([1.1520,1.1544]\cdot10^{-12}\) (191) |
| Qwen, sparse residual | 0, 319, 639 | \(1.540\cdot10^{-11}\) | \(2.998\cdot10^{-15}\) | \([5.3230,5.3258]\cdot10^{-12}\) (319) |

The pointwise candidate log errors were bounded by \(3.20\cdot10^{-14}\) on the three LFM positions and \(6.40\cdot10^{-14}\) on the three Qwen positions for the two checked columns. These are six position witnesses. Full-panel native coverage requires enclosures across every row and relevant candidate. The measured elementary CDF discrepancies alone do not establish that a reported ranking changes, since they enter the residual mean multiplied by \(t'\) and the score span.

## Equal-byte stratification

The exploratory run followed the completed primary runs. For each original codec, row, seed and sample count \(n\), draw independent \(U_k\) uniformly in \(\{0,\ldots,G-1\}\) and use the grid word \(\lfloor(kG+U_k)/n\rfloor\) in stratum \(k=0,\ldots,n-1\). The integer implementation decomposes \(G\) by quotient and remainder to avoid overflow. Aggregated over \(k\), the \(nG\) equally weighted inputs hit every original output word exactly \(n\) times. Hence the mean has the same expected value as the original inverse-CDF estimator, even when \(n\) does not divide \(G\). For a fixed scalar integrand, the law of total variance with stratum as conditioning variable implies weakly smaller variance. This also holds for the independently stratified two residual sides. Finite-seed empirical RMSE can increase. The experiment uses vocabulary-ID order and the same 32 seed labels. It leaves the primary bytes and results intact. The seed-0 stream digests, scores-file hashes and per-seed outcomes are stored in the two `results/transfer-strata-*` folders.

| Codec | LFM primary RMSE | LFM stratified RMSE | Qwen primary RMSE | Qwen stratified RMSE |
|---|---:|---:|---:|---:|
| Sparse signed residual | 0.000338408 | 0.000308886 | 0.000033151 | 0.000024618 |
| Direct teacher ID | 0.001227508 | 0.000440882 | 0.000245885 | 0.000052732 |
| Head plus sampled tail | 0.000292679 | 0.000241853 | 0.000024669 | 0.000015405 |
| \(k_3\) with FP32 teacher log-probability | 0.018726498 | 0.014658991 | 0.001988114 | 0.002031230 |
| Shared Q4 signed residual | 0.001132530 | 0.000504109 | — | — |

Head plus sampled tail gives the lowest gap RMSE among these methods on both panels. Direct teacher IDs, signed sparse packets and head-plus-tail all selected the true best in every seed on both panels. The Q4 comparison conditions on an identically reconstructed anchor distribution for every row. Transferring an anchor model, caching its logits, or running it on demand has storage or compute costs in addition to row packet bytes. A posteriori CDF summaries require access to writer weights. The row packets also presume a shared codec definition, token ordering, position mapping, and identical decoding of the center; an archive that ships these should account for their metadata once. The positive-only baseline stores FP32 head entries and tail mass, so its expected finite arithmetic score has quantization error too. The \(k_3\) baseline stores FP32 teacher log probabilities and uses expm1 on candidate-dependent ratios, which requires a separate analysis for confidence intervals. Today’s byte accounting establishes comparisons at the tested head size and ID representation.

Reproduce the six numerical witnesses with `python tests/transfer_packet_audit.py --mode lfm --rows 0 95 191` and `python tests/transfer_packet_audit.py --mode qwen --rows 0 319 639`. Reproduce the full exploratory statistic with `python experiments/transfer_strata.py lfm` and `python experiments/transfer_strata.py qwen` once the native sources in `build` are available.

## Complete native-input audit of the archived packets

The final run covers 192 LFM Vulkan, 192 LFM CPU and 640 Qwen positions, each with all candidates. It evaluates the effective implemented sampling law and arithmetic against the native-logit target. Seed zero produced 97/120, 104/120 and 1/1 decisive intervals for the signed correction, and 105/120, 107/120 and 1/1 for the head-tail baseline, respectively. A direct teacher-ID cache decided 75/120, 70/120 and 0/1. On CPU the conservative numerical allowance changed one head-tail decision from decisive to unresolved. When a Qwen row with an exact power-of-two range made the original logarithmic range reduction fail an assertion, we preserved the issue, used the binary exponent and reran all 640 rows. Reproduce from the original sample/range and packet files using `python experiments/transfer_numeric.py qwen` and the analogous `lfm` and `lfm-cpu` modes. [All row and pair enclosures](../results/transfer-numeric/) · [Exact power-of-two regression](../tests/transfer_packet_audit.py)
