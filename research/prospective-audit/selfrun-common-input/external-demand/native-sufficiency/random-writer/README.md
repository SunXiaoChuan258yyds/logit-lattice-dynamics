# Randomized writing for a single subsequent native comparison

At \(V=248320\) tokens and \(N=147838\) positions, a writer can spend **720,360 bits per row (2.90094 bits per coordinate, rounded up)** and achieve expected excess below \(10^{-4}\) for every fixed pair in the class below. The deterministic-writer lower bound of 9.3916 bits per coordinate already holds on a subclass. Both guarantees bound expected excess for each fixed hidden pair. In the randomized protocol the expectation includes the writer's private coins. It concerns a choice between two candidates by mean native double-precision KLD. It provides no replay of absolute scores or ancillary diagnostics. [Deterministic theorem and proof](../appendix.tex).

## Domain and quantifiers

Use the b13032 scalar arithmetic, separate binary32 operations with round-to-nearest, and binary64 sums. At each active coordinate the decoded log value lies in \((-16,0]\). Take \(p_{ij}\) to be the actual binary32 \(\operatorname{expf}(\ell_{ij})\) there and zero elsewhere. Require \(p_{ij}\in[2^{-24},1]\) at each active coordinate and \(m_i=\sum_jp_{ij}\le1.01\). Each candidate supplies finite binary32 logits in \([-71,0]\) with maximum zero on each row. Its **executed** row log normalizer \(C\) lies in \([0,13]\). Both restrictions on library outputs can be checked directly. In exact arithmetic \(e^{-16}>2^{-24}\) and \(\log V<13\). The UCRT documentation gives no unconditional one-ulp bound for every argument. The original 2,048-level witness family satisfies these conditions by its finite certificate. Applying a constant shift before the native call requires a separate check because that operation can change the executed score. [Native scorer, lines 195–247](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/tools/perplexity/perplexity.cpp#L195-L247), [UCRT floating-point support](https://learn.microsoft.com/en-us/cpp/c-runtime-library/floating-point-support), [bounded witness certificate](../bounded-machine.json).

For each teacher panel \(P\) and pair \((A,B)\) satisfying those conditions, the expected excess is at most the reported bound over the private coins used to write \(P\). A pair may depend on \(P\) if it is chosen independently of the realized coins given \(P\). The writer never receives the pair. A client allowed to inspect the packet and then choose an adversarial pair has a stronger guarantee to demand. Reusing the packet for a fixed list preserves each marginal guarantee. A guarantee for the simultaneous worst result or for a choice among a larger menu needs additional analysis.

## Message and fixed width

Choose an integer \(Q\). Independently over all \(i,j\), put \(y_{ij}=\lfloor Qp_{ij}\rfloor+B_{ij}\) with \(B_{ij}\) Bernoulli of mean \(\{Qp_{ij}\}\). Inactive coordinates round exactly to zero. Since all positive \(p_{ij}\) are binary32 values at least \(2^{-24}\), both \(2^{47}p_{ij}\) and \(2^{47}m_i\) are integers. The latter is below \(2^{48}\). Charge 64 bits per row for this exact integer. Exact Bernoulli trials here can use 47 fair bits per coordinate and an integer comparison. Only their outcomes are transmitted. If the probability-grid condition is removed while retaining finite nonnegative binary32 weights of mass at most 1.01, 150 bits suffice for the mass in units of \(2^{-149}\), with 149 fair bits for each rounding trial.

Every row has \(\sum_j y_{ij}\le L=\lfloor1.01Q\rfloor+V\). Adding a slack count gives exactly \(\binom{V+L}{V}\) possible integer vectors under that cap. The writer transmits the fixed-width enumerative rank. The proof holds with computationally unbounded encoder and reader. The audit checks the rank and its inverse exhaustively at small dimensions and takes the exact bit length of the full-dimensional integer count. The stored coordinate counts allow zero rows, sparse rows and dense rows in the same code. Randomized rounding predates this application. [Suresh et al., §§2.1–2.2](https://proceedings.mlr.press/v70/suresh17a/suresh17a.pdf#page=3), [Cover, enumerative source encoding](https://doi.org/10.1109/TIT.1973.1054929).

## Machine and random error

Let \(r_{ij}=z^B_{ij}-z^A_{ij}\), \(c_i=(\max_j r_{ij}+\min_j r_{ij})/2\), and \(h_{ij}=r_{ij}-c_i\). The candidate bounds give \(|h_{ij}|\le71\). Cancelling the common teacher term yields the ideal difference using the native rounded weights and native normalizers,

\[
D=\frac1N\sum_i\left[m_i(c_i+C^A_i-C^B_i)+\sum_jp_{ij}h_{ij}\right].
\]

For the executed native difference \(G=K_A-K_B\), write \(g_k=k/(2^{53}-k)\). Before the native product, the rounded subtraction \(\ell-z\) lies in \([-16,71]\) and its rounded sum with \(C\) in \([-16,84]\). Each operation has absolute rounding error at most \(2^{-18}\). The product error is bounded by \(84p\,2^{-24}+2^{-150}\), including gradual underflow. The absolute sum of rounded products is bounded by \(84(1+2^{-24})m_i+V2^{-150}<85\). A signed sum of \(V\) products differs from its exact sum by at most \(85g_V\). The binary64 row reduction and final division contribute at most \(85(1+g_V)g_{N+2}\) on the mean. The bound also covers parenthesizations of the row reductions with at most \(N-1\) nontrivial additions on any path. Thus

\[
|G-D|\le \epsilon =
2\left[1.01(2^{-17}+84\,2^{-24})+V2^{-150}
+85g_V+85(1+g_V)g_{N+2}\right]<0.000025532571 .
\]

The reader replaces \(p_{ij}\) in the centered sum by \(y_{ij}/Q\), computes the sign of \(\widehat D\), and selects A when it is nonpositive. All inputs to the comparison, including \(C\), are dyadic rationals. Multiplying by \(QN\) and a common power of two permits an exact integer comparison. With the pair fixed, the error \(\widehat D-D\) is centered and has variance at most \(\sigma^2\), where

\[
\sigma=\frac{71V}{2Q\sqrt{NV}} .
\]

If \(D\) and \(G\) have opposite signs or \(D=0\), the true gap is at most \(\epsilon\). Otherwise a wrong choice requires a one-sided noise deviation of at least \(t=|D|>0\). Its probability is at most \(\sigma^2/(\sigma^2+t^2)\). This follows by applying Markov's inequality to the square of the signed noise plus \(\sigma^2/t\). Multiplying by the true gap \(\le t+\epsilon\) gives expected excess \(\le\epsilon+\sigma/2\), since \(t\sigma^2/(\sigma^2+t^2)\le\sigma/2\). Alternatively, Hoeffding's bound gives \(\epsilon+71V/(2Q\sqrt{eNV})\). [Hoeffding, Theorem 2](https://www.cs.rpi.edu/academics/courses/spring06/random/hoefding.pdf#page=4).

| \(Q\) | Count cap \(L\) | Fixed bits per row, including mass | Bits per coordinate | Expected excess upper bound from the variance | Hoeffding upper bound |
|---:|---:|---:|---:|---:|---:|
| 496,640 | 749,926 | 807,936 | 3.253609 | 0.000071853 | 0.000081722 |
| 310,400 | 561,824 | 720,360 | 2.900935 | 0.000099645 | 0.000115436 |

## One bit on the original bounded witnesses

The 2,048-level balanced permutations have common mass \(M\) and public rounded weight endpoints \(l=2.3452007553714793\cdot10^{-6}\) and \(u=6.374916665663477\cdot10^{-6}\). Transmit one Bernoulli bit per coordinate, decoded as \(u\) with probability \((p-l)/(u-l)\) and as \(l\) otherwise. The probabilities are rational, so fair bits with rejection implement the draws exactly. For every fixed separating menu of the original half-vocabulary construction the native normalizers agree, \(r=96\mathbf1_S-a\) and \(h=\pm48\). Use the common \(M\) for the midrange term. Here \(\sigma\le24(u-l)\sqrt{V/N}\). The original two-action machine error is below \(0.000020034\). The same variance argument gives expected excess below \(0.000082706\), and the Hoeffding argument gives less than \(0.000096059\). These constants cover all permutations and fixed menus of this construction. The 65,536-level witness with suppression \(2^{45}\) is outside its range. [Arithmetic certificate](../bounded-machine.json), [Suresh et al., binary rounding](https://proceedings.mlr.press/v70/suresh17a/suresh17a.pdf#page=3).

Run `python -B audit.py` in this directory for the exact counts, error constants and physical perturbation checks. The checks use the existing standalone Windows writer/scorer build and synthetic teacher and candidate tables. Repeating a native row \(N\) times permits grouped binomial simulations over the full panel size. At \(Q=310400\), a one-step change on the original candidate grid reverses the executed preferred action. The smallest observed gap was approximately \(2.0264\cdot10^{-6}\) in magnitude. In that case 190 of 384 draws chose the worse action, for mean excess \(1.003\cdot10^{-6}\). The three dense perturbations and a sparse 21,000-active-coordinate example with unequal candidate normalizers had sample mean excess below \(1.430\cdot10^{-5}\). The inequalities above establish the expectation guarantee for the full declared class. [Audit script](audit.py), [numerical certificate](certificate.json).
