# What a reusable signed residual packet can guarantee about KL rankings

Fix a finite vocabulary, a teacher distribution \(p\), and a normalized reconstruction \(a\) known to the reader. Full teacher probabilities are available to the writer. For two future positive candidate distributions define \(d_i=\log q_{B,i}-\log q_{A,i}\), so that the desired full-teacher difference is \(\Delta=p^\top d\). This eliminates the unknown teacher entropy. Every finite real score vector is realizable up to a constant: take positive \(q_A\) and normalize \(q_{A,i}\exp d_i\) to obtain \(q_B\). Thus a worst case over score oscillation \(R=\max d-\min d\) is meaningful for KL differences.

Put \(t=\tfrac12\|p-a\|_1\). At \(t=0\), return \(a^\top d\) with no stochastic correction. For \(t>0\), set \(\alpha=(p-a)_+/t\) and \(\beta=(a-p)_+/t\), with disjoint supports \(P,N\). The writer samples \(L\ge1\) independent pairs \((I_\ell,J_\ell)\) from a coupling \(\pi\) of \(\alpha,\beta\). The reader uses
\[
\widehat\Delta=a^\top d+
   \frac{t}{L}\sum_{\ell=1}^{L}(d_{I_\ell}-d_{J_\ell}).
\]
Its mean is \(\Delta\) for every fixed \(d\). Each signed empirical row has unit mass, though some coordinates may be negative. Absolute teacher KL would require additional teacher-only information. A cache with unnormalized weights must specify a normalized \(a\) and use it at both ends.

## Sharp single-draw guarantees when future candidates are unknown

For a discrete distribution \(\nu\), define \(s(\nu)=\max_A\nu(A)(1-\nu(A))\). Restrict the optimization to couplings of the prescribed residual marginals and to the displayed signed estimator. For \(t>0\), the following is the exact one-pair minimax variance:
\[
\inf_{\pi}\ \sup_{\operatorname{osc}(d)\le R}
  \operatorname{Var}_\pi\!\left[t(d_I-d_J)\right]
=t^2R^2\{s(\alpha)+s(\beta)\}.
\]
Independence attains the infimum. For \(L\) independent pairs with a common coupling, divide both sides by \(L\).

To see this, normalize the scores to \([0,1]\) when \(R>0\). The variance under \(\nu\) is a convex quadratic in the vector of scores, so its maximum on the cube occurs at a vertex. The vertex indexed by \(A\) gives variance \(\nu(A)(1-\nu(A))\). With independent \(I,J\), the two variances add. Since \(P,N\) are disjoint, the score on each side can be chosen separately to attain its maximum. For any coupling, choose maximizing indicators on both sides. Complement the second one if their covariance is positive. The variances are unchanged and the covariance is now nonpositive. The variance of their difference is at least the same sum. Rescaling gives the assertion, including \(R=0\).

The corresponding **exact worst-case single-pair range** is the same for every coupling:
\[
 \sup_{\operatorname{osc}(d)\le R}\operatorname{osc}_{(I,J)\sim\pi}
   [t(d_I-d_J)]
 =tR\bigl(\mathbf1_{\{|P|>1\}}+\mathbf1_{\{|N|>1\}}\bigr).
\]
Here the inner oscillation ranges over pairs having positive mass. With more than one token on each side, the bipartite edge support contains two disjoint edges. If every edge touches one endpoint of a fixed edge \((i,j)\), nontrivial marginals require edges \((k,j)\) and \((i,l)\), which are disjoint. Otherwise a disjoint edge is immediate. Give the endpoints on the first disjoint edge scores \(R,0\) and those on the second \(0,R\). The upper bound is the triangle inequality; a singleton side contributes zero range. When both marginals admit a half-mass subset, the minimax variance is \(t^2R^2/2\). This is a result for an unrevealed unrestricted contrast. If the actual contrast is known to the writer, positively coupling the sorted score values can lower that contrast's variance by increasing covariance. An order tuned for one contrast need not help another.

## Equal bytes and the direct-teacher comparator

With \(b\) bytes per ID and total row budget \(B\), let \(h_s\) include all bytes needed to reconstruct the anchor, \(t\), support metadata and format information, and let \(h_d\) be the direct writer's corresponding overhead. Compare \(L=\lfloor(B-h_s)/(2b)\rfloor\) signed pairs to \(M=\lfloor(B-h_d)/b\rfloor\) independent teacher IDs. An already resident anchor can have zero extra storage; a shared model or table transferred for the audit must be charged or amortized. If teacher-head replay is available, compare it directly as well. These expressions assume fixed-width IDs, \(L,M\ge1\), and no special packing of repeated IDs.

For a given \(d\), independent residual sampling beats the direct sample mean in variance precisely when
\[
\frac{t^2}{L}\{\operatorname{Var}_{\alpha}(d)+\operatorname{Var}_{\beta}(d)\}
<\frac{\operatorname{Var}_p(d)}{M}.
\]
For the two worst-case envelopes on this **fixed row**, replace the two residual variances by \(R^2s(\alpha),R^2s(\beta)\) and the direct one by \(R^2s(p)\). The coarse distribution-free variance envelopes are \(t^2R^2/(2L)\) and \(R^2/(4M)\), respectively. The signed envelope is smaller at \(t<\sqrt{L/(2M)}\), giving \(t<1/2\) when the overheads match and \(M=2L\). The same threshold compares the two elementary independent-summand Hoeffding scales. One cannot infer that signed sampling beats direct sampling for every \(d\). For example,
\[
p=(1-2e,e,e),\quad a=(1-2e-t,e+t/2,e+t/2),\quad
d=(0,1/2,-1/2).
\]
Here \(0<t<1-2e\), \(\alpha\) is a singleton and \(\beta\) is uniform on two tokens. One signed pair has variance \(t^2/4\); two direct IDs have variance \(e/4\). Taking \(t=0.1,e=0.001\) makes the signed variance ten times larger. The proof also identifies cheaper variants outside this class, such as recording a singleton once if the writer can declare and encode that support.

## A finite candidate library at 95% and the role of rounding

Let the fixed rows have nonnegative weights \(w_i\) summing to one. They may come from the same document. The following probability is over the writer's randomness conditional on all rows, model outputs and the candidate library. For \(H\ge1\) fixed contrasts \(d^{ij}\), define \(R_{ij}^{+},R_{ij}^{-}\) as their oscillations on supports of the sampled positive and negative laws on row \(i\). For a zero residual the summand below is zero and no IDs are required. Draw each ID independently across sides, draws and rows. Put
\[
 V_j=\sum_{i:t_i>0}
 \frac{w_i^2t_i^2}{L_i}\bigl[(R^+_{ij})^2+(R^-_{ij})^2\bigr].
\]
With probability at least \(1-\delta\), **all** \(H\) absolute errors in the weighted gaps are at most
\[
 h_j=\sqrt{\tfrac12 V_j\log(2H/\delta)}.
\]
Apply scalar Hoeffding to the \(2\sum L_i\) independent terms for a fixed contrast, then take a union bound. Shared packets across different candidates are allowed. At 95%, \(\delta=0.05\). A signed interval excluding zero certifies that fixed-panel comparison at the simultaneous level. For a \(C\)-candidate library, \(H={C\choose2}\) protects all comparisons, including a winner selected from this library using the same packet. The true regret of that choice is bounded above by the maximum of the simultaneous upper loss differences to all challengers, including zero for itself. To certify every margin post-selection one must protect the declared library. If positive and negative IDs are coupled within each pair, use the range of the pair difference in a pairwise Hoeffding bound instead; the two-independent-ID scale need not hold.

The support-specific oscillations can be used by a reader only with verified support information. A reader possessing just the sampled IDs may always use the full-vocabulary oscillation for each side. Observed extremes of sampled IDs need not cover the support. A writer could transmit a superset via a bitmap, a list of blocks, or a versioned deterministic rule; include the bytes and verify containment. The formula concerns ideal probabilities and arithmetic. For a quantized record let \(a',t'\) be what the reader actually uses; let the sampling laws \(\alpha',\beta'\) correspond to the actual finite sampler. If
\[
 \operatorname{TV}(a',a)\le e_a,\quad |t'-t|\le e_t,\quad
 \operatorname{TV}(\alpha',\alpha)\le e_+,\quad
 \operatorname{TV}(\beta',\beta)\le e_-,
\]
then the mean-bias allowance per row is at most \(R[e_a+e_t+|t'|(e_++e_-)]\). This follows by adding and subtracting the two exact residual expectations, whose difference has magnitude at most \(R\). Use the realized \(t'\), the supports of the actual laws, and independent generator assumptions for the random radius. Add the weighted bias allowances and an explicit numerical scoring tolerance. If a reconstructed \(d\) has coordinatewise error at most \(e_d\), its plug-in error is at most \((1+2|t'|)e_d\) before dot-product roundoff. Construct both residuals using exactly the reader's normalized anchor whenever possible. A zero-value flag for a positive but rounded-away mass requires its truncation allowance. A fixed simulation seed provides reproducibility; it does not provide a confidence statement conditional on that seed.

## A sharp obstruction for an unrestricted future library

For one exact packet define \(\hat p=a+t(\hat\alpha-\hat\beta)\), where hats denote the empirical residual distributions. For a query chosen **after seeing the packet**, its exact worst absolute gap error is
\[
 \sup_{\operatorname{osc}(d)\le R}|(\hat p-p)^\top d|
 = Rt\{\operatorname{TV}(\hat\alpha,\alpha)+
         \operatorname{TV}(\hat\beta,\beta)\}.
\]
A zero-sum signed error vector attains its positive mass on the indicator of its positive coordinates. The positive and negative residual supports are disjoint, so their two \(\ell_1\) errors add. If \(\alpha,\beta\) are uniform over \(n_+,n_-\) tokens, respectively, each empirical law sees at most \(L\) tokens. Its missed mass bounds its TV error from below. Consequently every realized packet admits a legitimate contrast with error at least
\[
 Rt\{(1-L/n_+)_+ +(1-L/n_-)_+\}.
\]
The maximizing contrast can depend on the true distribution as well as the packet. This is a simultaneous worst-case obstruction; it does not give an algorithm that finds the bad pair from the packet alone. Nor does it predict the error of any independently generated actual model pair. It rules out advertising finite-library calibration as uniform accuracy for arbitrary future queries.

## Prior work and independent checks

- The positive/negative decomposition is the finite Hahn–Jordan decomposition. A maximal coupling of \(p,a\) matches their common mass; conditional on a mismatch its two marginal laws are precisely \(\alpha,\beta\). Finite differences of expectations with positive and negative measure-valued components and variance-sensitive coupling have long been used in stochastic simulation. Multilevel Monte Carlo also estimates corrections between successive estimands. The packet is a use of these identities. [Heidergott and Vázquez-Abad](https://research.vu.nl/en/publications/measure-valued-differentiation-for-markov-chains/) · [Variance and coupling, equation (43)](https://jmlr.org/papers/volume21/19-346/19-346.pdf#page=29) · [Giles, 2008](https://doi.org/10.1287/opre.1070.0496)
- Speculative decoding already samples the normalized positive part of a target-minus-proposal difference after rejection. Its task is to return an exact autoregressive sample. Here both residual sides are sampled to estimate contrast expectations for later readers. ACL 2025 sparse logit sampling uses sparse (potentially importance-weighted) samples to provide unbiased teacher targets for distillation. The direct teacher-ID mean is a strong same-byte comparator. [Leviathan et al., Algorithm 1 and Appendix A](https://proceedings.mlr.press/v202/leviathan23a.html) · [Anshumann et al., §4 and Appendix A.7](https://aclanthology.org/2025.acl-long.885/)
- Schulman's \(k_3=r-1-\log r\) adds a mean-zero likelihood-ratio control variate when samples are drawn under the denominator law. It estimates a specified KL and needs probability ratios; its linear correction differs from this reusable signed measure. TIKE integrates selected top tokens and uses off-policy importance weights to estimate KL regularization during training. The top-K choice, reduced variance and importance correction are established ideas. [Schulman's original note](http://joschu.net/blog/kl-approx.html) · [TIKE, ACL 2026](https://aclanthology.org/2026.acl-long.405/)
- PULSE corrects approximate model-example scores by acquiring additional full evaluations and gives finite-sample best-model results. Its expensive observation is a model-example score. Here the writer observes the teacher at encoding and pays bytes for reusable per-token corrections; the reader need not query that teacher. When subsequent full queries are allowed, include the relevant finite-population controls. [PULSE, §§2–3](https://arxiv.org/html/2605.10405v1) · [Finite-panel audit precedents](RANK_AUDIT_PRIOR.md)

The targeted sources establish the identities and related algorithms above. Priority for the fixed-marginal minimax specialization has not been established. Exact rational checks enumerate binary score vertices, seven feasible couplings of unequal two-atom marginals, degeneracies, and adaptive and pointwise counterexamples. These checks exercise mathematical fixtures. No model-panel outcomes enter them. [Exact tests](../tests/residual_packet_theory.py)

