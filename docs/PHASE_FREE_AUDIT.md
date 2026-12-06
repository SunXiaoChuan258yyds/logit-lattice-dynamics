# Randomized readback of a fixed U4 packet without a common phase

This note studies a reference process that knows the clean logits and the public quantizer before the cache is realized. An auditor later receives advice and can read 32-byte payload blocks. For every fixed legal packet, independent random addresses give a confidence interval for the realized forward KL. On a repeated physical 64-code block family, the dependence on the KL margin and the error probability is optimal up to constants in worst-case block reads. On the existing Federalist packets the simplest sampler has almost no decision power at 0.01 nat. Reading influential coordinates before sampling improves coverage at a substantial byte cost.

## Information and probability

For coordinate \(i\), let \(p_i\) be the clean softmax mass, \(l_i\le h_i\) its two possible decoded logit errors and \(x_i\in\{0,1\}\) the realized upper-code indicator. Errors include the subtraction error of the reference implementation. Single-code coordinates have \(l_i=h_i\). Each fetched U4 group contains 64 codes, except for the shorter final group. The reader knows the row layout, advice framing and address of the payload. The writer may choose any vector of legal indicators, with arbitrary dependencies. Payload authentication and out-of-cell errors are separate tasks.

The probability guarantee is pointwise in the committed packet and over the auditor's address choices. A reference process can privately draw addresses before the writer acts if its draws are independent of that writer. Alternatively, it can keep the reference table and generate a fresh index after commitment without reading any payload. The serialized per-audit record below supports either order. If a writer observes the sampled addresses before choosing codes, this pointwise statement gives no guarantee for its adaptive choice. For \(J\) separately fixed packets a familywise claim follows by using risk \(\delta/J\) for each, even if the same private sample was prepared for reuse. Multiple proposed KL thresholds on one packet can all use the same interval at risk \(\delta\). Trying multiple sample sizes and choosing one after seeing its result requires simultaneous bounds or a preassigned risk allocation.

## Interval and a computable sampling distribution

Write \(Z=\sum_i p_i\exp(e_i)\), \(m=\sum_i p_i e_i\) and \(D=\log Z-m\), where \(e_i=l_i+x_i(h_i-l_i)\). Write \(Z_-\), \(Z_+\) for the sums with every error low or high. Set \(a=1/Z_+\), \(b=1/Z_-\), \(Z_c=(Z_-+Z_+)/2\) and \(m_c=\sum_i p_i(l_i+h_i)/2\). If \(a=b\), every positive-mass coordinate has one error and the reference process can compute \(D\). Otherwise set

\[
 g_i=p_i(\exp(h_i)-\exp(l_i)),\quad w_i=p_i(h_i-l_i),\quad
 c_i(t)=t g_i-w_i,\quad s_i=\max(|a g_i-w_i|,|b g_i-w_i|).
\]

For any fixed reference-selected set \(H\), read its coordinates exactly and let \(L=\sum_{i\notin H}s_i\). The optimal positive scalar in \(tZ-\log t-1-m\) is \(1/Z\), which lies in \([a,b]\). Hence

\[
 D=\min_{a\le t\le b}\left\{tZ_c-\log t-1-m_c+
              \sum_i(x_i-\tfrac12)c_i(t)\right\}.
\]

With \(L>0\), choose \(n\) independent tail coordinates with probabilities \(q_i=s_i/L\), omitting zero scores, and replace the tail sum in this formula by
\[
 \frac1n\sum_{j=1}^n (x_{I_j}-\tfrac12)\frac{c_{I_j}(t)}{q_{I_j}} .
\]
Call the resulting minimum \(\widehat D\). More generally take any probabilities positive on nonzero scores and \(R\ge\max_{s_i>0,\ i\notin H} s_i/q_i\). With the stated \(q_i\) one may take \(R=L\). For each \(t=a,b\) the sampled summand has the correct mean and lies in \([-R/2,R/2]\). Hoeffding's inequality at the two endpoints gives, with probability at least \(1-\delta\),
\[
 |\widehat D-D|\ \le\ r_n=R\sqrt{\frac{\log(4/\delta)}{2n}}.
\]
Indeed the sampling error is affine in \(t\), so its largest absolute value on the interval occurs at an endpoint. Uniform perturbations of the objective change its minimum by at most the same amount. There is no unbiasedness claim for the minimum. After interpolation between the estimated endpoint corrections, the estimated objective is \(At+B-\log t\). Use \(t=\min(b,\max(a,1/A))\) for \(A>0\) and \(t=b\) otherwise. If \(L=0\), the preselected coordinates suffice exactly.

The head-only center omits the entire tail and has deterministic error at most \(L/2\). It can be used as a first decision with zero error, with a fallback to the fixed-\(n\) randomized interval. A forced binary comparison with budget \(\tau\) is correct on the confidence event when \(|D-\tau|>r_n\). Returning a verdict only when the interval is entirely on one side of \(\tau\) bounds the unconditional chance of an incorrect verdict by \(\delta\) on every fixed packet and guarantees a verdict on that event when \(|D-\tau|>2r_n\). These inequalities include a numerical guard when a finite representation is used. They give no conditional error rate among accepted decisions. There is no uniform promise of a verdict at the budget boundary.

The bound tracks cancellation between \(Z\) and \(m\). If all legal errors lie in one interval of width \(W\), the mean value theorem gives \(g_i=w_i\exp(\xi_i)\), \(l_i\le\xi_i\le h_i\), for positive widths. Thus \(s_i\le w_i(\exp(W)-1)\), and \(L\le W(\exp(W)-1)\). In particular the radius scales quadratically with a small global width. For heterogeneous rows the displayed two-endpoint scores are directly computable. Sampling probabilities proportional to \(s_i\) minimize the range bound \(\max_i s_i/q_i\) for the stated centered, one-coordinate estimator, since any feasible bound is at least \(\sum s_i\). This says nothing about optimal row-specific block algorithms.

## Advice sizes, precision and reads

For a vocabulary of at most 65,536 entries one possible externally framed schema occupies \(48+11|H|+7n\) bytes per audit.

| Part | Contents | Bytes |
|---|---|---:|
| Common header | Six binary64 values \(a,b,Z_c,m_c,R,\eta\) | 48 |
| Each prescribed coordinate | uint16 token, one lower-nibble byte, two binary32 coefficients \(c_i(a),c_i(b)\) | 11 |
| Each random draw | uint16 token, one lower-nibble byte, two signed int16 endpoint coefficients, normalized by \(R q_i\) | 7 |

The decoder multiplies the two signed integers by \(R/32767\). It multiplies each reconstructed coefficient by \(x_i-1/2\). Repeated coordinates count in the sample mean, repeated blocks are fetched once. At most \(\min(G,|H|+n)\) distinct payload blocks are read for \(G\) physical groups. No per-group metadata or clean logits need to accompany the online request. The offline compiler reads the full reference and metadata, uses \(O(V)\) working memory, and can build a sampling table in \(O(V)\) time for \(V\) logits. With cumulative weights sampling takes \(O(n\log V)\) time. Determining the head with a full sort costs \(O(V\log V)\). These costs and the advice should be counted when the reference process is part of the deployment. For a larger vocabulary replace the token field by \(\lceil\log_2(V)/8\rceil\) bytes. Row offsets, version framing, random seeds used for reproducibility, transport overhead and block seek latency are separate from these fixed-schema payload counts.

A rigorous finite implementation first chooses outward-rounded, positive \(a,b\) enclosing all possible \(1/Z\), and computes the scores with those actual endpoints. Dyadic upper scores \(d_i\ge s_i\) give exact implementable probabilities proportional to integer weights and \(R\ge\sum d_i\). Integer rejection sampling realizes this finite law with unbiased random bits. The reference process encloses \(Z_c,m_c\) and each coefficient to its chosen precision. A certified common additive guard can sum \(b|\Delta Z_c|+|\Delta m_c|\), one half the sum of the maximum endpoint errors of the head coefficients, and the tail's per-draw maximum normalized-coefficient rounding error times one half. The ideal int16 quantization term is \(R/(4\cdot32767)\) under nearest rounding. Include any extra reference approximation and decoder evaluation error by interval arithmetic, and transmit an upper enclosure for the total as \(\eta\). Add \(\eta\) to \(r_n\) and to any deterministic bound for which it is needed. Ambiguous coefficient rounding can be enclosed directly. Overflow requires wider fields or a different rowwise numerical scale. A census upper bound of \(G\) reads for arbitrary precision allows a full reference coefficient table or a live reference compiler. A tiny precompiled advice string alone need not support that fallback.

## A physical lower bound at 0.01 nat

Fix \(h=5/16\). Repeat \(G\) identical 64-code blocks, each with one clean logit 0, one \(15h\), and 62 copies of \(14.5h\). The min–max U4 grid has spacing \(h\) and the repeated values fall halfway between codes 14 and 15. The positive logits and their binary32-rounded probability-weighted center are within a factor of two, so centered subtraction is exact on the positive logits by Sterbenz's lemma. The centered zero is also exact. Differences of the centered group anchors in binary64 recover \(15h\). Thus the scale and midpoint are realized by the physical layout used in the experiments. Independently allow each block to be either all 62 low or all 62 high, with the two anchor codes fixed. A block read reveals exactly one hidden bit. This family is allowed even with one unknown threshold inside each group.

Let \(f\) be the high-block fraction, \(\alpha=62\exp(14.5h)/(1+\exp(15h)+62\exp(14.5h))\), \(z_0=1-\alpha+\alpha\exp(-h/2)\) and \(d=\alpha(\exp(h/2)-\exp(-h/2))\). Then
\[
 D(f)=\log(z_0+fd)-\alpha h(f-\tfrac12),\qquad
 D'(f)=\frac{d}{z_0+fd}-\alpha h .
\]
On \([1/4,5/16]\), \(0.0160<D'(f)<0.0227\), and \(D(1/4)\in(0.00948,0.00949)\), \(D(5/16)\in(0.01068,0.01070)\). The fixed 0.01-nat threshold has a unique crossing \(f_*\) there. The total score for an empty head is \(L=\max(|D'(0)|,|D'(1)|)\in(0.0521,0.0523)\). The derivative on the stated interval lies between \(0.30L\) and \(0.44L\). The bounds follow by direct evaluation of the displayed scalar expressions and monotonicity of \(D'\).

Take \(k_-=\lfloor Gf_*\rfloor-j\) and \(k_+=\lceil Gf_*\rceil+j\), \(j\ge1\), with both proportions in this interval. In each experiment distribute exactly \(k_-\) or \(k_+\) high blocks uniformly over their possible positions. Let \(\Delta=(k_+-k_-)/G\). Their distances to the KL threshold are both bounded above and below by absolute positive multiples of \(L\Delta\), by the derivative bounds and the grid spacing. Write \(\gamma\) for the smaller KL distance. Any algorithm returning a binary verdict correctly with probability at least \(1-\delta\) on **every** such fixed packet has worst-case block budget
\[
 n\ \ge\ c\min\!\left\{G,\ \frac{L^2}{\gamma^2}\log\frac{1}{4\delta}\right\}\qquad (0<\delta<1/4).
\]
A selective reader can always abstain. The lower bound applies to a required correct decision on the margin-separated class, or to an estimator with enough precision to decide it.

To see the bound, include the reference advice and all independent algorithm coins in the transcript. They have identical laws under the two experiments. Conditional on any previous \(t\) distinct reads and \(s\) observed high blocks, the next fresh bit is Bernoulli with probabilities \((k_\pm-s)/(G-t)\), even for an adaptive choice of the next address. Early stopping can be padded with fresh reads. When \(n\le G/8\), the second probability lies in \([1/8,1/2]\) and the two probabilities differ by at most \(8\Delta/7\). The Bernoulli KL upper bound \((u-v)^2/(v(1-v))\) and the chain rule give transcript KL at most \(32n\Delta^2\). A test with both errors at most \(\delta\) needs transcript KL at least \(\log(1/(4\delta))\) by the Bretagnolle–Huber testing inequality. If \(n>G/8\), the linear alternative already holds. The proof permits unlimited, randomized reference-only advice. The two priors are a proof device for a worst-case fixed-packet requirement. No probabilistic writer assumption enters the conclusion. Matching is for physical query count on this family at admissible grid-separated margins. A compression lower bound for the number of reference-advice bits and instance-optimal bounds for checkpoint rows remain open. [Canonne, §3](https://arxiv.org/abs/2202.07198)

## Existing Federalist packets

This exploratory diagnostic reuses 96 clean rows and 384 saved shared-phase packets per checkpoint, four packets per row and two rows per essay. The auditor uses only reference-derived advice and addressed payload reads. The scorer checked all 1,152 packet hashes, all coordinates' legality and agreement of its full KL with the saved KL to \(10^{-10}\) nat. The packet panel was produced with a common phase. The method accepts arbitrary legal packets, but a representative empirical population of heterogeneous writers was not tested here. Seeds in this retrospective run are deterministic replay seeds. The theorem uses truly independent audit randomness. The reconstruction and guard of \(10^{-10}\) plus measured coefficient rounding use binary64 and do not implement the directed-rounding proof above.

At \(\tau=0.01\) nat and fixed \(n\) the nominal risk is 0.05 per packet. Without a prescribed head, median \(L\) was 1.0391, 0.8744 and 1.5524 for DistilGPT2, OPT-125m and Pythia-1B. Median absolute distance to budget was 0.00982, 0.01139 and 0.00834 nat. With \(n=256\), the respective median half-widths were 0.0961, 0.0809 and 0.1436 nat. Exactly 0, 0 and 1 packets had true margin greater than twice their computed half-widths. Ten Pythia-1B packets actually produced a decision at this sample size.

| Head coordinates | Random draws | Advice B | DistilGPT2 decisions / mean reads | OPT-125m decisions / mean reads | Pythia-1B decisions / mean reads |
|---:|---:|---:|---:|---:|---:|
| 0 | 2 | 62 | 0 / 1.74 | 0 / 1.48 | 0 / 1.71 |
| 0 | 64 | 496 | 0 / 21.61 | 0 / 15.52 | 1 / 18.13 |
| 0 | 256 | 1,840 | 0 / 53.62 | 0 / 40.00 | 10 / 43.38 |
| 64 | 0 | 752 | 47 / 29.76 | 127 / 26.78 | 99 / 37.22 |
| 104 | 0 | 1,192 | 59 / 45.51 | 151 / 42.59 | 117 / 57.35 |
| 64 | 64 | 1,200 | 90 / 63.34 | 187 / 52.31 | 148 / 66.92 |
| 256 | 0 | 2,864 | 88 / 98.50 | 178 / 97.15 | 148 / 123.59 |
| 418 | 0 | 4,646 | 107 / 144.00 | 195 / 147.50 | 172 / 181.61 |
| 256 | 256 | 4,656 | 233 / 182.10 | 282 / 156.26 | 252 / 191.88 |

Each count uses all 384 packets of that checkpoint. Reads are distinct physical blocks averaged over those packets. For a nonempty head, rank coordinates in decreasing \(s_i\), break ties by index, and stop after the head when its deterministic interval decides. Otherwise use the requested fixed number of tail draws. The nearly equal-advice head-only controls use the same score ranking and the same deterministic radius \(R/2\). Fetching the wider head also changes its payload cost. These controls do not establish global optimality among deterministic block policies. The head and random indices and the full header are charged on every audit. As an example, 64+64 costs about 3,227, 2,874 and 3,341 bytes in advice plus payload if every fetched block is charged 32 bytes (the final short block can reduce this). The larger scheme costs approximately 10,483, 9,656 and 10,796 bytes on the same convention. Every returned decision in the displayed rows matched the independently decoded verdict. The undecided packets and the gap to the shared-phase 7-byte index are central to interpreting these results. There is no measured wall-clock or generalization benefit in this diagnostic.

## Prior work and incremental content

Hansen and Hurwitz introduced unequal-probability finite-population sampling with replacement. Hoeffding's bounded-sum inequality supplies the probability estimate. Sensitivity-weighted uniform approximation of a parameterized objective is an established method; Raj, Musco and Mackey describe this connection explicitly. Approximate database query processing has also used precomputed summaries to select read partitions, including Rong et al.'s randomized partition picker. The steps specific to this cache model are the two endpoint sensitivities of the centered KL objective, advice that decodes the sampled physical nibbles without online logits or scales, and the embedding of a two-sided fixed-budget statistical test in a legal group64 cache. The statistical inequalities, approximate counting argument and sampling principle are standard. This search, conducted December 6, 2026, did not establish priority for an abstract sampling scheme. [Hansen and Hurwitz (1943)](https://doi.org/10.1214/aoms/1177731356) · [Hoeffding (1963), Theorem 2](https://www.cs.rpi.edu/academics/courses/spring06/random/hoefding.pdf) · [Raj, Musco and Mackey (2020)](https://proceedings.mlr.press/v108/raj20a.html) · [Approximate Partition Selection for Big-Data Workloads using Summary Statistics](https://sing.stanford.edu/site/assets/publications/approx-vldb20.pdf)

## Reproducing the diagnostic

Run from the repository root with the six archived Federalist inputs (three advice-MODEL.npz and three advice-packets-MODEL.bin) in build/strong-cache. The scorer opens the physical stream separately from the reader and checks the archived SHA-256 for every physical packet. Its replay collects all draw prefixes to compare the fixed strategies. The staged read count for an individual strategy charges the unique blocks used up to its stopping point; it is not measured device I/O or latency. The row records store every verdict or abstention along with its input packet hash, truth, nominal radius and read count.

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
python -B experiments/phase_free.py --out build/phase-free-rebuilt.csv.gz
~~~

[Executable replay](../experiments/phase_free.py) · [Per-packet observations](../results/phase-free/rows.csv.gz)
