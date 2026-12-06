# A one-sided reference under a byte limit

A writer with the teacher probability vector can store lower bounds on some token probabilities and use every remaining ID to sample the missing mass. All candidates read the same bytes. This experiment was designed after the original two panels had been inspected. Its predictions on those panels are exploratory.

## Row format and guarantees

Let \(P\) be the normalized teacher row used for sampling, \(H\) the stored tokens and \(b_i\le P_i\) their nonnegative stored masses. Put \(b_i=0\) off \(H\), \(T=1-\sum_i b_i\), and \(r=(P-b)/T\) for \(T>0\). Given \(N\) independent draws \(I_j\sim r\), the reader evaluates
\[
 \widehat\Delta=b^\top d+\frac{T}{N}\sum_{j=1}^N d_{I_j},\qquad d=\log q_B-\log q_A .
\]
Each realized row is a nonnegative probability distribution, including rounding residuals on retained tokens. At \(T=0\) the head is exact. Otherwise the estimator is unbiased for \(P^\top d\), with conditional variance \(T^2\operatorname{Var}_r(d)/N\). Individual absolute KL scores also need teacher entropy. The paired difference eliminates it.

With vocabulary width \(w=2\) or \(4\) bytes, row budget \(B=3076\), and mass width \(s=2\) or \(4\) bytes, a variable head uses two bytes for the count, \(k(w+s)\) bytes for the IDs and masses, and \(N(k)=\lfloor (B-2-k(w+s))/w\rfloor\) residual IDs. All formats reserve at least one ID. A preagreed fixed count uses no count field. The reader derives \(T\) from the decoded head. It never needs the encoder or the teacher. Each row has exactly 3,076 bytes including padding. The masses are little-endian IEEE binary16 or binary32 probabilities rounded toward zero. An ordinary nearest rounding can overshoot \(P_i\), invalidating this one-sided representation.

For \(\operatorname{osc}(d)\le R\), the exact maximum variance for fixed \(H,b\) is \(R^2T^2s(r)/N\), where \(s(r)=\max_A r(A)(1-r(A))\). Variance is convex in the score vector, so a maximum over the unit cube occurs at a binary vertex. This gives the computable upper bound \(R^2T^2/(4N)\). For fixed \(k\), the largest \(k\) probabilities maximize the total stored lower mass because downward rounding is increasing. Exhaustively minimizing \(T(k)^2/N(k)\) over feasible counts therefore minimizes this latter bound over all such encoded heads. A tie selects the smallest count. This establishes neither exact worst-case variance optimality nor a pointwise guarantee against a different codec.

A second choice minimizes \(T(k)/N(k)\). From \(P=b+Tr\) and the conditional variance decomposition, \(\operatorname{Var}_P(d)\ge T\operatorname{Var}_r(d)\). If two omitted tokens have positive probability, take \(d\) supported on them with \(r^\top d=0\). The head then has zero variance and the two component means agree. Consequently
\[
 \sup_{\operatorname{Var}_P(d)>0}
 \frac{\operatorname{Var}(\widehat\Delta)}{\operatorname{Var}_P(d)}
 =\frac{T}{N}.
\]
This also holds at \(T=1\) for nonconstant contrasts. The zero-residual case has zero variance. Thus the relative objective gives the sharp normalized worst-case value in the stated nondegenerate class. The two objectives need not choose the same head. Including \(k=0\) compares to IID sampling with the same count-header reservation. A direct-only codec can spend its two saved bytes on IDs.

Liu, Regier, Tripuraneni, Jordan and McAuliffe already integrate the heaviest terms, sample the remainder, and choose \(k\) under an evaluation budget. Proposition 2, equations (19)–(21), uses the unsquared tail mass divided by the remaining evaluations. Cohen, Duffield, Kaplan, Lund and Thorup previously select heavy items with certainty in a fixed-size, without-replacement scheme for arbitrary later subset queries. Their guarantees constrain the number of retained items and permit dependence between inclusion indicators. Here the budget charges bytes and distinguishes a probability-bearing token from a sampled ID. The separate empirical question is how precision, budget and the candidate contrast affect ranking or uncertainty. [Liu et al., ICML 2019, Proposition 2](https://proceedings.mlr.press/v97/liu19c/liu19c.pdf#page=3) · [Cohen et al., SIAM Journal on Computing, sections 1 and 7](https://doi.org/10.1137/10079817X)

## What is gained by allowing any control mass?

For a known nonnegative vector \(b\) of arbitrary mass let \(u=\sum(P-b)_+\), \(v=\sum(b-P)_+\). With independent samples from the two normalized residual laws \(\alpha,\beta\), respective counts \(N_+,N_-\), use \(b^\top d+u\overline d_+-v\overline d_-\). Each zero side can be omitted. Its exact worst variance over \(\operatorname{osc}(d)\le R\) is
\[
 R^2\left(\frac{u^2s(\alpha)}{N_+}+\frac{v^2s(\beta)}{N_-}\right).
\]
The two residual supports are disjoint, so one contrast can maximize both terms. With continuous count allocation and the elementary bound \(s\le 1/4\), the least upper envelope at \(N_++N_-=N\) is \(R^2(u+v)^2/(4N)\), attained by allocating counts in proportion to \(u,v\). The exact variances can favor a different split. For fixed head probabilities and a constant tail \(c\), a median of the tail probabilities minimizes \(\sum_{i\notin H}|P_i-c|\). This minimizes the stated coarse envelope before integer rounding and metadata costs. Even in this restricted family, the median need not minimize a particular contrast's variance.

The additional analytic diagnostics use 256 downward-FP32 head probabilities, an FP32 tail constant and an FP32 positive residual mass, after which the negative mass follows from the decoded control's total. The split is the better integer adjacent to the continuous allocation for the decoded masses. Reported numbers are conditional variances with ideal side masses for that split. They exclude possible finite mass-field bias. These diagnostics do not claim a deployed two-sided codec. The exact-head and sampled-tail comparator uses the original layout and its actual residual count.

## Numerical target and a simultaneous decision interval

The writer maps its finite binary64 inputs to integer probabilities on a grid of size \(G=2^{52}\). It floors the coordinates and assigns the missing units to the first largest coordinate. The resulting integers sum to \(G\). For an exactly normalized input the resulting TV discrepancy is at most \((V-1)/G\); the sum of the downward errors off this coordinate bounds TV. The downstream writer, choice of \(k\), stored masses, residual CDF and total residual mass are then exact on this grid. A mass rounded toward zero is still on the grid because its binary spacing at the incoming scale either divides the grid spacing or is an integer multiple of it. The code compares the objectives by integer cross multiplication, samples a uniform integer in the residual mass range using bounded integer sampling, and uses the exact int64 cumulative frequencies. Floating CDF rounding and cancellation between positive and negative samples are both absent.

For rows \(i\) with nonnegative weights \(w_i\) summing to one and \(J\) candidate pairs fixed independently of the packet, put \(R_{ij}=\operatorname{osc}(d_{ij})\), available from all candidate logits. If \(\operatorname{TV}(P_i,p_i)\le e_i\) for the intended teacher, and \(a_{ij}\) bounds scoring arithmetic including aggregate roundoff, then with probability at least \(1-\delta\) every reader gap lies within
\[
 \sqrt{\frac{\log(2J/\delta)}2
   \sum_i\frac{w_i^2T_i^2R_{ij}^2}{N_i}}
 +\sum_i w_i(e_iR_{ij}+a_{ij})
\]
of its exact intended gap. Apply Hoeffding to the independent ID contributions and take a union bound. A fixed library's data-dependent winner is covered when all its pairs are included. This probability concerns the ideal independent draws conditional on the rows and candidates. Recorded PCG64 seeds are deterministic reproductions. An arbitrary query chosen after looking at a realized packet has exact worst error \(RT\,\operatorname{TV}(\hat r,r)\) against the grid teacher on one row. The finite-library interval does not bound every such query.

The native experiment checks every teacher and candidate row. For \(x=\max z-z_i\in[0,512]\), evaluate \(\exp(-x)\) as a precomputed \(\exp(-j/16)\) times the degree-eight Taylor polynomial in \(-(x-j/16)\), \(j=\lfloor16x\rfloor\). The table uses correctly rounded 60-digit Decimal exponentials followed by binary64 conversion. The computed fraction is in \([0,1/16)\), its subtraction is exact by Sterbenz's lemma when \(j>0\), and the alternating remainder is below \((1/16)^9/9!\). The eight nested evaluations \(1-f a/k\) have intermediate values of magnitude at most one. Under nearest binary64 arithmetic, each step injects at most \(4u\) absolute error and contracts the incoming error by at most \(1/16\), where \(u=2^{-53}\). Forming \(x\) from native binary32 values costs at most \(512u\) absolute error. These errors, table rounding and the final product yield relative term error below \(2\times10^{-13}\). All products in this range are normal. For \(V\le10^6\), a positive sum in any binary order has relative error bounded by \((V-1)u/(1-(V-1)u)\). The program uses \(\eta=2\times10^{-13}+2Vu\) as the relative denominator allowance. It bounds the TV distance via the measured distance to the independently calculated normalized terms and \(2\eta+5\times10^{-15}\). It bounds each computed log probability by comparison with \(-x-\ln\sum\exp(-x)\) from the independent denominator, charging \(2\eta+5\times10^{-13}\). The logarithm of the approximate denominator uses correctly rounded 60-digit Decimal arithmetic. An independent slower interval implementation checks representative fixtures.

The encoder and scorer reject any audited row exceeding \(10^{-8}\) TV, \(10^{-8}\) native log-probability error, or \(\max|\log q_i|>600\). The interval therefore needs only a public writer profile and candidate outputs. The computation reserves \(3\times10^{-8}\) nat per row for the two candidate log-probability errors and arithmetic. With at most 1,538 IDs, 768 exact head masses and 640 panel rows, positive weighted dot products, finite means, candidate subtraction and interval evaluation together fit within the remaining \(10^{-8}\) margin at these score magnitudes using the same elementary summation bound. The public profile must be checked, or its limits replaced, on any other panel. Arbitrary logits supplied to the generic reader alone have no automatic numerical certificate.

## Reproduction

From the repository root, run the following after assembling the frozen native logits. One CPU BLAS thread avoids oversubscription.

~~~powershell
$env:OPENBLAS_NUM_THREADS="1"
python tests/adaptive_head.py
python experiments/adaptive_head_transfer.py qwen
python experiments/adaptive_head_transfer.py lfm
~~~

The source reader uses the originally sampled 640 Qwen rows and all 192 LFM Vulkan rows. The LFM Vulkan capture failed its teacher-backend cross-check. A complete CPU archive can be scored separately with the mode lfm-cpu. Every study output contains per-row conditional pair variances, per-seed rankings, simultaneous seed-0 intervals, and the serialized seed-0 witnesses of all four one-sided formats. The reported conditional root mean variance is the square root of the average over candidate pairs of \(\sum_i\operatorname{Var}(\widehat\Delta_{ij})/n^2\). The empirical RMSE additionally depends on the 32 chosen seeds. These quantities can rank close methods differently. [Writer and reader](../experiments/adaptive_head.py) · [Native precision check](../experiments/adaptive_head_numerics.py) · [Panel experiment](../experiments/adaptive_head_transfer.py) · [Exact small examples](../tests/adaptive_head.py)


## Equal-byte stratification in token ID order

Let the residual integer masses sum to \(M>0\), with cumulative weights \(c_i\) in token ID order. Draw \(U_j\) independently and uniformly among \(0,\dots,M-1\) for \(j=0,\dots,N-1\), and decode the first token with \(c_i>\lfloor(jM+U_j)/N\rfloor\). No permutation, stratum label, probability or seed is transmitted. The reader uses the same layout and the same ordinary sample mean. Across all pairs \((j,U_j)\), the integers \(jM+U_j\) enumerate \(0,\dots,NM-1\), so each original integer word occurs exactly \(N\) times after division. The average over strata is exactly the residual law.

The mass of token \(i\) in stratum \(j\) is the integer length of
\([Nc_{i-1},Nc_i)\cap[jM,(j+1)M)\) divided by \(M\). The implementation merges these endpoints and evaluates the within-stratum conditional variances on the actual candidate logits. If \(\nu_j\) denotes this conditional law, the exact row variance for contrast \(d\) is \(T^2N^{-2}\sum_j\operatorname{Var}_{\nu_j}(d)\). Using \(\frac1N\sum_j\nu_j=r\) and the variance decomposition shows that this is at most \(T^2\operatorname{Var}_r(d)/N\) for every fixed \(d\). The same full-vocabulary Hoeffding radius remains valid because draws from distinct strata are independent. Decomposing \(M\) by division with remainder avoids overflow in sampling. The numerical diagnostic of intersection lengths checks that \(MN<2^{63}\). [Finite-word exhaustive tests](../tests/adaptive_head.py)

The comparison includes adaptive FP16, fixed FP16, the Liu-style FP16 criterion and a fixed-256 FP32 head with conditional-tail IDs. For the last method the head IDs, nearest FP32 masses and serialized FP32 tail mass follow the original public experiment, with the same new integer strata as the three other writers. The resulting expected weights can have nonunit mass. The code checks their \(L^1\) discrepancy from the grid teacher at \(10^{-7}\) on every row; this costs at most \(10^{-7}\operatorname{osc}(d)\), since a normalized-candidate log ratio has minimum at most zero and maximum at least zero. This experiment shares the per-row seeds across the four formats. The original 53-bit stratified writer has a different finite CDF and stays separately archived. All analyses in this section were added after observing the initial panels. The standalone IID comparison labelled head_tail selects the top-256 by probability, breaking boundary ties by token ID; the matched FP32 stratified comparator uses the historical encoder's exact head IDs. [Equal-mechanism experiment](../experiments/adaptive_head_strata.py) · [Original stratified experiment](../experiments/transfer_strata.py)

~~~powershell
$env:OPENBLAS_NUM_THREADS="1"
python experiments/adaptive_head_strata.py qwen
python experiments/adaptive_head_strata.py lfm
~~~


## Results on the two original panels

All values below are conditional root mean pair variances, in micro-nats per token. Each variance is integrated over the precise sampling law for the actual candidate vectors. The independent packet-seed experiment and its empirical RMSE are recorded separately.

| IID writer or analytic control | LFM Vulkan, 120 pairs | Qwen, one pair |
|---|---:|---:|
| Direct teacher IDs | 1188.39 | 303.849 |
| FP32 fixed head and sampled tail, probability-sorted ties | 282.76 | 23.592 |
| FP32 fixed head and constant median tail, both residual signs | 277.39 | 23.487 |
| FP32 fixed head and constant mean tail, both residual signs | 409.65 | 38.116 |
| FP32 downward, absolute-bound choice of head | 279.06 | 21.401 |
| FP16 downward, fixed 256 | 245.01 | 19.286 |
| FP16 downward, Liu-style relative choice of head | 254.45 | 20.353 |
| FP16 downward, absolute-bound choice of head | 238.87 | 19.096 |

For independent sampling, reducing head precision while faithfully sampling the rounding remainder accounts for most of the difference from the FP32 fixed-head design. Against the already competitive fixed FP16 control, the absolute-bound choice reduces conditional RMS by 2.51% on LFM Vulkan and 0.98% on Qwen. The respective median adaptive counts are 357 and 169. The median uniform-tail control gives only a small improvement over the zero-tail FP32 control. The normalized mean-tail variant increases conditional RMS in both panels. All four serialized IID methods select the dense winner in every one of their 32 packet seeds. On Qwen their seed-0 simultaneous intervals all decide the sole comparison. On LFM the corresponding counts are 108/120 for the absolute FP16 choice and 106/120 for each of the other three. [LFM Vulkan IID](../results/adaptive-head-lfm/summary.json) · [Qwen IID](../results/adaptive-head-qwen/summary.json)

The frozen LFM Vulkan teacher failed its independent backend check; the LFM entries describe that captured array. The Qwen rows represent the same two deployment outputs, so 640 positions or 32 packet draws do not increase the number of model pairs. A reduction in conditional variance changes neither of the original two finite-panel winners. [LFM native cross-check](LFM_TRANSFER_SOURCE.md) · [Qwen source and sample](RANK_TRANSFER_USE.md)


| Same integer-stratified sampling rule | LFM Vulkan conditional RMS | LFM 32-seed RMSE | Qwen conditional RMS | Qwen 32-seed RMSE |
|---|---:|---:|---:|---:|
| Original fixed FP32 head and sampled tail | 243.34 | 251.67 | 22.193 | 20.879 |
| FP16 downward, fixed 256 | 203.12 | 210.87 | 17.674 | 19.642 |
| FP16 downward, Liu-style relative choice of head | 203.52 | 205.46 | 17.047 | 18.218 |
| FP16 downward, absolute-bound choice of head | 207.27 | 200.42 | 17.166 | 15.767 |

Stratification changes the ordering of the conditional variances. Fixed FP16 has the smallest value on LFM Vulkan. The Liu-style choice has the smallest on Qwen. The difference between the two adaptive criteria on Qwen is 0.119 micro-nat. The absolute-bound choice has the lowest realized 32-seed error on both panels, illustrating the sampling variability of this metric. All four references preserve the finite-panel winner for all 32 seeds on both panels. The earlier FP32 sampled-tail implementation with a floating CDF recorded empirical stratified RMSEs of 241.85 and 15.405 micro-nats. Its seeds and finite CDF differ. The matched rows above measure the benefit of the representation under one common sampling mechanism. [LFM Vulkan matched strata](../results/adaptive-head-strata-lfm/summary.json) · [Qwen matched strata](../results/adaptive-head-strata-qwen/summary.json) · [Historical LFM strata](../results/transfer-strata-lfm/summary.json) · [Historical Qwen strata](../results/transfer-strata-qwen/summary.json)

The independent decoder reads the published raw bytes and the candidates' native logits without importing the codec. It verifies the witness hashes, recomputes each aggregate pair gap and checks the conditional-variance summaries from the per-row arrays. [Disk-only replay](../tests/adaptive_head_replay.py)

