# Risk intervals from randomly opened gold records

## Fixed libraries and documents

Freeze the target libraries, document frames, document weights and candidate contrasts before obtaining labels. Within each library–source cell, use $N$ eligible documents with equal weight, forecasts $f_{ij}$ and valid pre-audit physical gap intervals $[L_{ij},U_{ij}]$ for each contrast $j$. Document $i$'s true signed gap $g_{ij}$ averages every registered token position of that document. Freeze the forecaster and draw a simple random sample $S$ of $s\ge1$ **distinct documents** from this target cell, independently of its hidden outcomes. A random permutation followed by a predeclared fixed-size prefix suffices. If the libraries share documents, the same document draw can be reused across libraries. Charge every newly opened full teacher article in each library in which it is opened. Old selected pilots have no inclusion probabilities in this experiment. Previously opened target documents may instead form a fully known stratum. Sample from the rest and combine by actual stratum sizes.

Fix a contrast and suppress $j$. Let $e_i=g_i-f_i$, $a=\min_i(L_i-f_i)$, $b=\max_i(U_i-f_i)$, and
$$
 \widetilde g=N^{-1}\sum_{i=1}^N f_i+s^{-1}\sum_{i\in S}e_i,\qquad
 \rho=
 \begin{cases}
 1-(s-1)/N,&2s\le N,\\
 (1-s/N)(1+1/s),&2s>N .
 \end{cases}
$$
The estimator is unbiased under the sampling design. For $J$ declared cell–contrast intervals, a simultaneous $1-\alpha$ confidence family is obtained by taking
$$
 \widetilde g\ \pm (b-a)\sqrt{\rho\,\ln(2J/\alpha)/(2s)}
$$
and intersecting each with the physical interval
$$
 \frac1N\left[\sum_{i\in S}g_i+\sum_{i\notin S}L_i,\ 
             \sum_{i\in S}g_i+\sum_{i\notin S}U_i\right].
$$
This is Bardenet–Maillard's sampling-without-replacement inequality applied to the residuals with both signs, followed by a union bound. The deterministic physical interval always contains the truth. An empty intersection therefore flags a failed confidence event or invalid inputs and should be reported. For $s=N$ the estimator is exact. Known positive stratum weights combine lower and upper endpoints on the simultaneous event without an independence assumption. If the candidate is selected after inspecting the same random labels, cover every pair that could enter the decision. To certify a fixed recommendation within a tolerance, each upper endpoint against a rival must lie below that tolerance. The resulting guarantee has design-based confidence $1-\alpha$.

For a different target, such as mean absolute gap error, the same construction applies to $g_i'=|g_i-f_i|$ with its own frozen predictor and bounds. Its lower bound is the distance from $f_i$ to $[L_i,U_i]$. Its upper bound is the larger endpoint distance. A study that averages absolute errors *after* aggregating signed gaps over documents should instead construct simultaneous intervals for the **mean signed gaps** and apply the absolute-value map to each interval. These are different estimands. For a pooled target, predeclare whether each library, document or candidate pair receives equal weight.

Tiny samples can give intervals as wide as the physical bounds. All coefficients and costs can be computed before running the design except the sampled residuals. Counting multiple token positions, candidate pairs or resampled orders as independent gold draws would understate uncertainty. The target here is a fixed set of library risks. No coverage for an unmeasured architecture follows from a convenience sample of libraries.

## Randomly sampled target libraries

To estimate the prevalence of a deployment failure **across libraries**, freeze a finite registry of $B$ eligible library units, the sampling seed mechanism, a fixed document benchmark for each, and a binary endpoint such as a frozen recommendation's dense regret exceeding $10^{-4}$. Select $k$ libraries uniformly without replacement and ascertain the endpoint on every selected library. A few sampled documents per selected library generally cannot label its full-panel event exactly. If simultaneous valid within-library intervals instead classify some selected libraries as ambiguous, allow both labels for each unresolved library and take the union of the resulting hypergeometric intervals. Allocate the total error probability between the within- and between-library steps.

If $X=x$ selected libraries fail and $F$ of the $B$ libraries truly fail, then
$$
 \Pr_F(X=j)=\frac{\binom Fj\binom{B-F}{k-j}}{\binom Bk}.
$$
An equal-tail $1-\alpha$ set retains each $F\in\{0,\ldots,B\}$ for which both $\Pr_F(X\le x)>\alpha/2$ and $\Pr_F(X\ge x)>\alpha/2$. Divide the extreme retained counts by $B$. The one-sided upper bound retains $\Pr_F(X\le x)>\alpha$. These inversions have coverage at least their nominal level by the discreteness of the two tails. In particular, observing zero failures has probability $\binom{B-F}{k}/\binom Bk$. Even zero failures among eight genuinely random libraries from a registry of 100 leave a one-sided 95% upper bound of 30%. Sampling several corpora from hand-picked model families gives a different population from sampling libraries. Any purposively chosen development units have to be removed, or treated as fully known with their correct finite-frame weights.

Neither design was run on the prospective panel for this note. These intervals control a frozen gap, a frozen loss or the proportion of failed libraries. They do not estimate when the deterministic read policy crosses its threshold.

## Primary references

- Angelopoulos et al., *Prediction-Powered Inference*, finite-population Corollary B.1, explicitly give the difference-estimator confidence interval with complete proxy predictions and a genuinely random labeled subset. [Author manuscript, Appendix B](https://arxiv.org/pdf/2301.09633#page=23)
- Bardenet and Maillard, *Concentration inequalities for sampling without replacement*, Corollary 2.5, gives the stated finite-population correction. [Bernoulli paper](https://arxiv.org/pdf/1309.4029#page=10)
- Exact finite-population binary intervals by test inversion predate this use. [A Note on Confidence Intervals for Proportions in Finite Populations](https://www.tandfonline.com/doi/abs/10.1080/00031305.1987.10475484)
