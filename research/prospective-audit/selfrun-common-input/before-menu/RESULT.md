# What a paired pilot reveals before buying a cache

A service stores one of two equal-budget teacher formats, A or B, before seeing a future batch. It reruns the teacher once if any menu in that batch lacks a certificate. A paired pilot records whether each format would certify the **same** historical menu at the frozen tolerance. Which format saves more reruns depends on how disagreements cluster within future publisher/panel groups. The full four-way pilot table can identify the direction of the saving even when both separate certificate rates leave it open.

## An exact interval from one pilot per group

Fix a target population of groups. A group specifies the teacher, panel, available records, and a distribution of menus. Conditional on that group, the $m$ future menus are independent draws from its distribution. The two formats may have arbitrarily dependent outcomes on each draw. The group may vary arbitrarily across the population. Let $(A,B,T,W)$ be its probabilities of A alone, B alone, both, and neither certifying one menu. Write $(a,b,t,w)$ for their population means. A representative one-menu paired pilot per group identifies this vector at population level. Let $p=A+T$ and $q=B+T$. The difference in probabilities of avoiding one shared rerun is $D_m=\mathbb E[p^m-q^m]$. A positive value favors A. A single group's realized batch and arbitrary shifts in the publisher population are separate targets.

**Theorem.** For $m=2$, the exact range over all group populations with the observed four-way probabilities is
\[
 a-b-h(a,w)-h(b,t)\ \le D_2\le\
 a-b+h(a,t)+h(b,w),\qquad
 h(x,y)=\frac{xy}{x+y},\quad h(0,0)=0 .
\]
Both endpoints are attained. Thus an extra nonfallback charge $c$ for A, measured in the same units as the price $F>0$ of a rerun, can be subtracted from both endpoints after multiplying them by $F$. With the population table known, all compatible deployments favor A in expected net cost exactly when the resulting lower endpoint is positive. A genuinely variable fallback charge requires group-specific accounting.

**Proof.** Since $A+B+T+W=1$,
\[
 p^2-q^2=A-B+AT+BW-AW-BT.
\]
For any two entries $X,Y$, $XY\le h(X,Y)$ because $X+Y\le1$. Also $\mathbb E h(X,Y)\le h(\mathbb E X,\mathbb E Y)$, by writing $h(X,Y)=X-X^2/(X+Y)$ and applying Cauchy–Schwarz. This proves both bounds. For the upper bound give a fraction $a+t$ of groups only the types A alone and both in proportions $a/(a+t)$ and $t/(a+t)$. Give the remaining fraction $b+w$ only B alone and neither in their observed proportions. All cross terms subtracted above vanish and both positive terms reach their upper values. Interchanging A and B attains the lower bound. Omit a group with zero weight. Mixing the two populations preserves the four observations and attains every intermediate value.

For example, $(a,b,t,w)=(.10,0,.50,.40)$ gives $D_2\in[.02,11/60]$. The separate rates $.60$ and $.50$ alone allow $D_2\in[-.14,.35]$, by independent extremal mixtures of their latent rates. Even the *same two rates* can have a different paired pilot, $(.40,.30,.20,.10)$, whose lower endpoint is $-.10$. If a rerun costs ten seconds and A charges 0.15 extra seconds per batch, the first table guarantees an expected saving of at least 0.05 seconds. These are population examples. Empirical zero counts require sampling uncertainty.

**Arbitrary batch size, still one pilot.** For $m\ge1$, choose four real scores $s_a,s_b,s_t,s_w$. They bound $D_m$ from above by $a s_a+b s_b+t s_t+w s_w$ whenever the following hold for every $0\le u\le1$:
\[
\begin{array}{ll}
 (1-u)s_w+u s_b\ge-u^m,&(1-u)s_a+u s_t\ge1-u^m,\\
 (1-u)s_w+u s_t\ge0,&(1-u)s_a+u s_b\ge(1-u)^m-u^m .
\end{array}
\]
The infimum over these four scores is sharp. For a lower bound interchange A and B and negate. Each constraint is a univariate polynomial inequality, verifiable at the endpoints and at the real roots of its derivative in the interval. A discretized mesh by itself does not certify a score.

To prove this, hold $q=u$ fixed. Then $0\le T\le u$, $0\le A\le1-u$, $B=u-T$, $W=1-u-A$. On this rectangle $(A+T)^m-u^m-s\cdot(A,B,T,W)$ is convex, so its maximum occurs at a vertex. The four vertices yield the displayed conditions. For sharpness take the convex hull of the graph of $p^m-q^m$ over the compact probability simplex. Its upper boundary gives the maximum expectation at each prescribed mean. Separating a point strictly above that boundary yields an affine majorant with arbitrarily close value at the prescribed mean. The constant is absorbed by the four scores since the components sum to one. Both extrema are attained by compactness, including at the boundary of the simplex. This reduction retains the pairing that separate pass-rate fits discard.

## More probes and a finite catalogue

Suppose each group provides $k$ paired menus sampled as in deployment and only these pilot marks (or identities which supply no additional information about the unsampled menus). Define $e_k(f;S)$ as the least uniform error of a polynomial of degree at most $k$ on $S$. There are two distinct sampling designs.

| Design within a group | $S$ | $f(s)$ for a batch of $m$ |
|---|---|---|
| Independent menu draws | $[0,1]$ | $s^m$ |
| Uniform distinct menus from a fixed roster of $N\ge\max(k,m)$ | $\{0,\ldots,N\}$ | $\binom{s}{m}/\binom{N}{m}$ |

For the second row the pilot and future batch are independent samples, each uniform without replacement **within itself**. They can overlap. If a sampling plan excludes the already-probed entries from the future batch in the same group, its conditional estimand must be recalculated. The group used to fit the pilot distribution may instead be a separate, independently drawn group.

**Proposition.** At equal nonfallback cost, the supremum of the diameter of $D_m$ over full paired $k$-probe laws is exactly $4e_k(f;S)$. Even with the population probe law known, the minimax pre-menu regret against the better of the two formats is $2F e_k$ for fixed choices and $F e_k$ for randomized choices. These are worst-law quantities; the actual paired law can have a singleton interval. They concern purchasing a format. Each issued certificate retains its original per-menu teacher guarantee.

A marginal probe count identifies expectations of every polynomial through degree $k$. In the independent design the count probabilities form the Bernstein basis. On the finite roster, if the count is $X$ and $s$ menus pass, then $\mathbb E[\binom Xj\mid s]=\binom kj\binom sj/\binom Nj$, $0\le j\le k$. For any degree-$k$ approximant within $e_k$, its paired marginal difference has fixed expectation and approximates $D_m$ to within $2e_k$. The diameter is at most $4e_k$.

The moment-approximation duality supplies two laws $\nu_+,\nu_-$ with matching moments through degree $k$ and difference $2e_k$ in expected $f$. Indeed a norm-one signed measure annihilating those polynomials and attaining the distance to their subspace exists by separation and Riesz representation; its two parts have mass $1/2$ because it annihilates constants. Double them. When $e_k=0$ the conclusion is immediate. In the first population draw the A and B propensities independently from $\nu_+$ and $\nu_-$. Conditional on these values generate independent binary A and B marks on each paired menu. In the second population swap the two laws. The full two $k$-bit vectors have the same joint distribution under both populations, and the two values are $+2e_k$ and $-2e_k$. On a finite roster assign the A and B pass sets independently and uniformly at their sampled sizes before sampling any labels. Conditional on the queried labels, the two mark vectors are independent across formats and have the matching marginal laws. Fixed common side information can be identical in these constructions. Disclosed outcome-predictive features restrict the class.

For any observed population law, take the midpoint of its sharp interval to decide the sign. The deterministic loss from a wrong sign is at most half its width. When the interval is $[-u,v]$ with $u,v>0$, choose A with probability $v/(u+v)$, giving regret $Fuv/(u+v)$, at most one quarter of the width times $F$. Choose the dominant side for one-sided intervals. The symmetric two-population construction attains both bounds. At $k=1,m=2$ the laws are a fair mixture on 0 and 1 and a point mass at $1/2$. The full four-way pilot is uniform in either population, yet $D_2=\pm1/4$. Conditioning on additional demand information may shrink this ambiguity.

**Sharp bounds for an actual finite-roster pilot law.** Enumerate integer compositions $v=(v_a,v_b,v_t,v_w)$ of $N$. Let $\lambda_v$ be the unknown fraction of groups of that type. For each pilot count vector $j$ summing to $k$, the probability is $\sum_v\lambda_v\prod_i\binom{v_i}{j_i}/\binom Nk$. Given all observed population probabilities, minimize and maximize
\[
 \sum_v\lambda_v\,
 \frac{\binom{v_a+v_t}{m}-\binom{v_b+v_t}{m}}{\binom Nm}
\]
subject to these equations and $\lambda$ in the simplex. The finite linear program is exact by sampling from each composition. Empty binomial coefficients are zero. If identities constrain the four cells, restrict to their admissible labelled assignments. If overlapping menus share files and decision bounds, exclude infeasible assignments before claiming sharpness for that specific cache deployment. With $m\le k$ the group statistic $\{\binom{X_A}{m}-\binom{X_B}{m}\}/\binom km$ is unbiased under either row of the table. No polynomial extrapolation is needed in that case.

## Relation to compatible teacher distributions

All four paired marks can occur for two deterministic coarsenings of one teacher and genuine forward-KL decisions on normalized files. Let the teacher be $(1,1,1,1)/4$. The two cells through it are the positive parts of the lines with directions $(1,-1,0,0)$ and $(0,0,1,-1)$ in the simplex. A may report the last two coordinates, B the first two. Consider each of the four menu contrasts $z=(1,-1,0,0),(0,0,1,-1),(1,-1,1,-1),(1,1,-1,-1)$. To make $\lambda z-c$ a log probability ratio, take a strictly positive probability vector $r$ with $\sum_i r_i e^{\lambda z_i}=e^c$ and use the two files $r$ and $r_i e^{\lambda z_i-c}$. This is possible for $0<c<\lambda$ by strict interpolation between the smallest and largest exponentials.

Choose $c>\gamma$ and $\lambda$ with $\lambda/4>c+2\gamma$. In each cell the teacher and its perturbations by $\pm(1/8)$ times the corresponding direction are strictly positive. For a contrast constant along that direction the signed gap is $-c$ throughout. For a nonconstant contrast the two perturbations give gaps of opposite sign with both magnitudes above $2\gamma$. Even a lottery cannot guarantee $\gamma$ there, since one of the two mistakes has probability at least one half. The four contrasts therefore realize B only, A only, neither and both. Mixtures specify how future menus are drawn with the teacher and the two cache formats fixed. This construction does not realize arbitrary pass sets on the specifically named experimental GGUF files or their fixed forecasts.

## Deployment protocol and audit

1. Freeze the unit sharing one teacher fallback, its size $m$, the two actual readers including numerical contract, tolerance, and demand design. Specify whether runs may share candidate forwards, pair calculations or already decoded data. Record the expected difference $c$ in *all* nonfallback costs, including the amortized cache write and any format-specific paid probes. A nonadditive decode charge needs its own batch measurement. A common setup cost cancels in a pair comparison but still enters comparisons with direct scoring.
2. Define the target publisher/panel population and any strata whose identity is available before purchase. Draw representative independent groups for each stratum and collect a paired pilot on the same menus for both formats, keeping all four outcomes. Menus inside one publisher or overlapping triples in one catalogue do not increase the number of independent publishers. For known target weights combine stratum endpoints with those weights. If a mass $\eta$ has no matched stratum and arbitrary marks, an interval $[L,U]$ for covered demand becomes $[(1-\eta)L-\eta,(1-\eta)U+\eta]$. Both new endpoints are attainable for an unrestricted missing stratum by assigning its menus wholly to one format. Support alone does not establish that the conditional group/menu law transfers.
3. With $G$ independent groups and one paired pilot each, all four cell means for each of $H$ predeclared pair comparisons fall within $\sqrt{\log(8H/\delta)/(2G)}$ of their empirical values with probability at least $1-\delta$ by Hoeffding and the union bound. Intersect each with $[0,1]$ and bound the endpoint formula using monotonicity of $h$. Optimizing over the simultaneous region keeps validity after choosing among these comparisons. An open-ended learned policy needs a separate evaluation split of independent groups or an appropriate uniform bound. For $m>2$, precommitted feasible lower/upper scores can instead be averaged over the pilots, with Hoeffding radius $(\max s_i-\min s_i)\sqrt{\log(2H/\delta)/(2G)}$ for each of $2H$ one-sided bounds. If scores are learned on evaluation groups, use their simultaneous four-cell region or independent calibration.
4. Multiply the resulting interval by $F$ and subtract $c$. With an independently valid interval $[c_-,c_+]$ subtract $c_+$ from the lower endpoint and $c_-$ from the upper, sharing the error budget. If fallback prices vary with groups, stratify by known price or bound a price-weighted pilot; multiplying two unconditioned means is generally invalid. Select A or B only on a strict sign. If a purchase is mandatory use the interval minimax decision above, in net-cost units. Include direct scoring as a named comparator whenever permitted. Forward-KL certification determines the pass bit; task accuracy and time are distinct utilities.

The executable reads one independent pilot per group in cell order A only, B only, both, neither. The following counts and charges are illustrative.

~~~sh
python -B replay.py --counts 4000 200 4000 1800 --rerun 10 --overhead 0.25
~~~

**Retrospective finite-population check.** Running `python -B replay.py` reads the 336 original AVX2 bitmap decisions and checks 1,330 rational four-cell tables, their two extreme mixtures and all zero-cell cases on the grid. Give equal demand to the four archived projection panels and uniform demand to their 84 menus. The mixed-only/pure-only/both/neither proportions are $(8,6,322,0)/336$. If only that aggregate one-pilot table were known, its sharp two-independent-menu interval would be $[-0.0115781,0.0291847]$ teacher reruns per batch. The actual four panel tables yield $+0.0109127$. For batches of $m$ distinct menus the *exact* saving on these four panels is
\[
 \frac{\binom{78}{m}-\binom{76}{m}}{4\binom{84}{m}} .
\]
It is positive through $m=78$, peaks at $m=11$ at 0.0276125 reruns per batch, and vanishes from 79 through 84. Even if a rerun took ten seconds, no distinct-batch size could repay 0.277 seconds of extra mixed processing under that demand assumption. Ten seconds is a sensitivity parameter. These are enumerated counterfactual requests on the frozen readers. Separate Gemma timings and the two teachers used here provide no population sampling guarantee or portable ten-second rerun price. [Archived projection forecasts](../heldout-layout/README.md) · [Separate Gemma request timings](../service-trial/times.tex)

## Closest prior results checked on 8 December 2026

- Wood studies the moment geometry and nonidentification of binomial mixtures. Wu and Yang use uniform approximation and moment matching in minimax estimation. These are prerequisites for the worst-law argument. [Wood, 1999](https://doi.org/10.1214/aos/1017939148) · [Wu and Yang, Appendix E](https://arxiv.org/abs/1504.01227)
- Dewasurendra proves the exact single-system diameter $2e_k(x^m)$, the square-root probe scale, projection and polynomial confidence intervals, and a capped adaptive extension. The fixed-rollout paper gives identified intervals from population count laws and evaluates distant horizons. These results preclude claiming the power-moment model or its phase transition as a new cache theorem. [Dewasurendra, full manuscript](https://raw.githubusercontent.com/andotheror/passk-forecasting-limits/main/main.tex) · [What Fixed-Rollout pass@k Evaluations Can Identify, Section 3](https://arxiv.org/html/2609.09245v1)
- Chen et al. use an unbiased combinatorial estimate within the measured budget. Yao et al. use an all-success reliability metric. Yang analyzes paired pass@k curves and crossovers with repeated generations and a prompt bootstrap. Distinct-menu counts, all-success utility and paired inference each have direct precedents. [Chen et al., Appendix A](https://arxiv.org/abs/2107.03374) · [Yao et al.](https://arxiv.org/abs/2406.12045) · [Yang, Section 2](https://arxiv.org/abs/2609.22547)
- The additional calculation here is the sharp range conditional on the **same-menu four-way pilot law**, its four scalar inequalities for general $m$, and its shared-rerun deployment price. The $4e_k$ result is an extension of the known single-system comparison by a paired swap construction. A classical generalized moment program gives the finite-roster LP. No general priority claim for the concave-envelope argument is warranted. The searched primary papers do not give the displayed four-cell endpoint formula or the finite-catalogue cache accounting above.

- Fréchet-class bounds and optimizing a Boolean event over compatible atom masses predate the present problem. Fixed-marginal contingency-table bounds provide another precedent for the finite trial LP. A single-row conjunction bound says little about a *difference* of all-menu outcomes when the same two formats are tested together. [Hailperin, 1965](https://doi.org/10.1080/00029890.1965.11970533) · [Computational and Analytical Bounds for Multivariate Bernoulli Distributions](https://doi.org/10.1007/s42519-021-00231-x) · [Bounds for cell entries in contingency tables](https://pmc.ncbi.nlm.nih.gov/articles/PMC17264/)
