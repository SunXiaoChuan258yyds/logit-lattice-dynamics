# Independent audit of matched-width sparse bounds

The common-offset reader gives a packet-only outer bound under the stated order and rounding of the two FP32 subtractions. The AVX2 reader also needs a quantitative contract for the exponentials, the addition path, and the final logarithm. The ideal reader gives an outer bound for an observation containing the exact head probabilities. Only the first two readers consume a physical sparse record as their teacher observation. This audit covers the three readers and their per-row proof. Release counts, full-panel empirical validation, and same-byte witness counts are separate results.

The reviewed reader, including the LFM350 vocabulary guard, had SHA-256 `4a688e1a9eac43fad37e40ad44c5a008ad4e9e2c0338e0639523c349c5359af7`. Its mathematical dependencies include the contrast offset, verified exponential, balanced sum, and candidate log-partition enclosure. [Reader](qeval_bounds.py) · [Contrast offset](../../../native/max_condition/peak_support.py) · [Exponential and sum](../../../../../experiments/verified_storage.py) · [Candidate softmax](../../../../../experiments/market_score.py)

## What the record proves

Put \(x_i=z_i-M,\ w_i=e^{x_i}\), where \(M=\max_i z_i\). Under the pinned writer, the observed value is \(y_i=\mathrm{RN}_{32}(\mathrm{RN}_{32}(x_i)-c)\) with a single finite binary32 \(c\). At a maximum it equals \(-c\). Monotonicity in \(z_i\) gives \(c=-y_{(1)}\), including when the selected IDs omit every exact maximizer. This uses a finite retained head and the ordinary IEEE subtractions in the writer.

With \(u=2^{-24}\), a finite rounded result \(y\) has preimage radius at most \(2u(|y|+1)\). Inverting both subtractions therefore places \(x_i\) within \(16u(|y_i|+|c|+1)\) of \(y_i+c\). The unused margin covers binary64 endpoint evaluation. For an omitted coordinate use the upper preimage endpoint at \(y_{(K)}\). Monotonicity gives the same cap for the entire half-line of possible omitted outputs, including a tie or a rounded shift of \(-\infty\). Intersect with \(x_i\le0\). The exact weights lie in the resulting outward boxes, and \(1\le\sum_i w_i\le V\). The transmitted tail is a deterministic function of the stored head and supplies no additional exact normalization equation. [Writer and layout](../../readers.py) · [Bound derivation](BOUNDS.md)

The ideal reader takes its head from the ordered raw teacher logits. For retained shifts down to \(-512\), the inherited relative error allowance encloses their probabilities. A dropped term has probability at most \(e^{-512}<2^{-700}\). The row uses a common total of one and the upper bound for the smallest retained head probability as the tail cap. For the closed rank constraint \(p_j\le p_{(K)}\), ordering tail coefficients and filling to this cap gives the exact extrema with exact head inputs. The implemented numerical boxes enlarge this set.

If the ideal observation also reveals a fixed tie rule, write “supremum” and “infimum” for its sharp endpoints. For IDs \(0,1,2,3\), take \(p=(3/16,3/16,1/4,3/8)\), \(K=2\), and break ties in ascending ID order. The head is \((3,2)\). The closed rank allocation assigns \(p_0=1/4,p_1=1/8\) to maximize \(p_0\). The same deterministic head requires \(p_0<1/4\) and permits values arbitrarily close to \(1/4\). More generally, interpolate any closed-rank solution with the positive original teacher: every strict tie inequality required by the observed head is restored by an arbitrarily small positive mixture. This establishes sharpness over arbitrary distributions consistent with this ideal observation. A restricted family of binary32 logits or trained networks is a different feasible set.

## Fractional optimization and rounding

For a weight box \(l\le w\le h\) and \(L\le s=\sum_i w_i\le U\), with \(L>0\), every finite proposal \(\mu\) gives
\[
  \sum_i w_i(d_i-\mu)\le A(\mu)
  =\sum_i\max\{l_i(d_i-\mu),h_i(d_i-\mu)\}.
\]
If \(A^\uparrow\ge A(\mu)\), division by \(L\) for \(A^\uparrow\ge0\), and by \(U\) otherwise, bounds the normalized residual from above. The upper support is at most \(\mu\) plus that bound. The bound \(\max_i d_i\) can also be used. Negating the contrast gives the lower endpoint. Sorting, cumulative sums, and ties in the proposed multiplier affect tightness only. At fixed denominator the largest available \(d_i\) receive mass first. The resulting numerator is concave and piecewise linear in \(s\). Its ratio has an interior maximizing value or maximizes at a boundary, and the associated value or marginal slope gives the dual equality in the closed box.

For \(T=\max(1,|\mu|,\max_i|d_i|)\), the exact differences have magnitude at most \(2T\). Their binary64 subtraction, product by \(l_i\) or \(h_i\), and at most 24 balanced addition levels cost less than \(2T\gamma_{26}\sum_i h_i\), up to subnormal losses, where \(\gamma_j=j2^{-53}/(1-j2^{-53})\). Both supported observation models have \(\sum_i h_i\ge1\) on actual records. Even a per-operation error of one least binary64 subnormal at all \(O(V)\) nodes is negligible relative to the slack in \(2^{-40}T\sum_i h_i\). The \(2^{-43}\) relative mass margin exceeds the 24-level nonnegative sum error. The final division, addition, and contrast offsets are rounded outward. The approximation to the exponential has a separately checked table, positive Taylor polynomial, and relative error below \(2^{-46}\) on \([-64,64]\). The factor \(2^{-44}\) in the endpoint construction covers that error, and the fallback upper bound for smaller inputs uses monotonicity at \(-64\). [Verified exponential derivation](../../../../../results/storage-interval/README.md)

I independently used SymPy's exact rational simplex solver on the variables \(p_i=w_i/s,\ t=1/s\) with constraints
\[
  \sum_i p_i=1,\qquad l_i t\le p_i\le h_i t,\qquad 1/U\le t\le1/L .
\]
Both signs of \(d\cdot p\) were checked. Five hand-chosen cases included zero lower bounds, fixed and variable mass, negative tied contrasts, and the deterministic head-tie example above. A further 72 cases used seed 44203 and dimensions 3 to 6. Each returned primal solution satisfied all constraints in exact rational arithmetic, and every computed outer interval enclosed both rational optima. The largest endpoint excess among the 72 cases was \(1.1100\times10^{-11}\). For example \(l=(1/2,0,0),\ h=(3/4,1/2,1/2),\ L=U=5/4,\ d=(2,1,-4)\) gives the exact interval \([-3/5,8/5]\). The repository's separate 24-case rational-vertex test also passed. [Existing vertex checks](check_bounds.py)

## AVX2 assumptions and their range

The installed Torch reported version `2.6.0+cpu`, Git `2236df1770800ffea5697b11b0bb0d910b2e59e1`, and AVX2 capability. The installed CPU DLL, qeval source, vector-reduction header, and float vector header matched all four hashes in the bound specification. The installed header implements one running sum per eight-lane vector, followed on the MSVC path by at most seven horizontal additions. The AVX2 `exp()` and `log()` wrappers call the SLEEF u10 functions. This evidence identifies the intended implementation. The conditional theorem requires the stated last-dimension dispatch and rounding mode, nonnegative exponent outputs, the declared elementary-function accuracy including \(\exp(-\infty)=0,\ \log(1)=0\), and the declared small-tail bound. The host capability and unit tests do not prove a uniform ulp guarantee for the compiled DLL. [Kernel contract and fingerprints](BOUNDS.md)

For finite binary32 logits and \(8\le V\le151936\) divisible by eight, set \(D=V/8+16\). For \(x_i\ge-64\), rounding the shift costs at most \(65u\) in its log weight. One ulp on the resulting normal exponential costs at most \(2u/(1-2u)\) in log scale. For \(x_i<-64\), both contributions per entry are at most \(e^{-63}(1+4u)+2^{-120}\), and their total is less than \(10^{-20}\). The sum is at least one before approximation. A nonnegative summand traverses at most \(D\) additions, each with relative log error at most \(u/(1-u)\) on the normal range. The allowance for subnormal losses is below \(10^{-27}\) in absolute mass even at the largest registered \(V\). The rounded log argument is in \([1/2,2V]\), where the one-ulp final log error costs at most \(26u\). These estimates leave slack in
\[
 |\ln S-c|\le\frac{(D+160)u}{1-u}
     =\frac{V/8+176}{2^{24}-1}.
\]
Intersect the resulting exponential interval with \([1,V]\) and the weight-box sum. The registration permits \(V=49152,65536,151936\), finite sorted head observations, and \(-1\le c\le32\). LFM350's teacher and all three registered candidates have width 65536. Smol360's four corresponding widths are 49152. [Publisher preflight](../../../publisher-transfer/preflight.json)

| Vocabulary | Conditional log-normalizer radius | Measured error for eight zero logits and all others FP32(-16.636) | Fraction of radius |
|---:|---:|---:|---:|
| 49,152 | 0.000376701377434 | 0.000365907585027 | 97.13% |
| 65,536 | 0.000498771697210 | 0.000487868786086 | 97.81% |
| 151,936 | 0.001142501899153 | 0.00113077762873 | 98.97% |

For these inputs each lane begins at one. The later exponential terms are just below half an ulp at one. A 90-digit grouped reference gives \(S=8+(V-8)\exp(\mathrm{FP32}(-16.636))\). The observed discrepancies show why a binary-tree-depth estimate for this forward sum would fail. Two additional pinned-writer probes per vocabulary used an actual maximum excluded by a rounded tie, and FP32 values of opposite extreme magnitudes giving an omitted shift of \(-\infty\). Both physical readers passed all nine cases. For the excluded-maximum probe, initialize all logits at \(-2^{-25}\) except one at \(-1000\), obtain the provisional top-\(K\), then raise one omitted ordinary logit to zero. These are checks of the pinned implementation on finite examples.

## Checking the empirical reference

The reviewed version of `compare.py` with SHA-256 `f942ba83336c205c4d74beff00ff8bbaae54b38a112a34fb87428c16633923e7` checks that every sparse interval contains the difference of two dense FP64 point estimates. A check against a rigorous dense reference should use the outward enclosure of that difference. The census archive gives individual lower and upper KL endpoints; outwardly subtract opposite endpoints. The natural archive gives three direct pair intervals at each position; reverse and negate their endpoints for the opposite orientation. Full containment verifies agreement. If partially overlapping intervals require a tighter reference, report the comparison as unresolved until it is refined. This consideration affects the independent empirical cross-check and the description of that check. The packet proofs above are independent of dense-outcome values. [Original comparison driver](compare.py) · [Natural row schema](../../natural/records/position-risks.json)

