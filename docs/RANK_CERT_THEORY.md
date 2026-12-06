# Comparing two checkpoints from a sparse teacher cache

For a fixed evaluation position, let \(p,q_A,q_B\) be positive distributions on the same \(V\) tokens. The reference \(p\) was available at cache creation. The reader later obtains both full candidate distributions. With natural logarithms, put \(d_i=\log q_{B,i}-\log q_{A,i}\). The difference that decides which checkpoint is closer to the original teacher is

\[
\Delta=D(p\|q_A)-D(p\|q_B)=\sum_i p_i d_i .
\]

A negative difference favors \(A\). Candidate logits can be used directly after subtracting their respective log partition functions. This comparison needs neither the teacher entropy nor an estimate of the two absolute KL values.

## What the reader observes

The pinned `asher/mlx-kld` writer converts output logits to FP32, subtracts an FP32 log-sum-exp, selects the top \(k<V\) entries, sorts the selected values before the BF16 cast, and writes their ordered int32 IDs and BF16 log probabilities. Its shard also contains the FP32 self-score `floor_kld`, computed by scoring the reconstructed reference against the original logits. The scorer reconstructs uniform omitted weights. Other software with the same project name uses a different tail score. [Pinned writer, lines 483–508](https://github.com/asher/mlx-kld/blob/320fd6e3c6cb6e5ec4218021a1a7124f68d9f9a2/src/mlx_kld/cache.py#L483-L508) · [Pinned scoring formula, lines 64–107](https://github.com/asher/mlx-kld/blob/320fd6e3c6cb6e5ec4218021a1a7124f68d9f9a2/src/mlx_kld/kld_math.py#L64-L107)

Sections 1–2 describe the ranked-ID/BF16 payload when the reader knows that its scores are rounded normalized log probabilities and that the reported order holds for \(p\). Section 3 adds the self-score. Section 4 gives the numerical conditions for using either result on a native shard.

### 1. Sharp range from the ranked payload

Write \(h_j=p_{i_j}\) for the reported IDs in their stored order, \(T\) for the omitted IDs, \(n=V-k\), and \(b_j\) for the stored log probabilities. Let \(C_j\) be the exact inverse rounding cell of \(b_j\) intersected with the allowed log-probability range. Under real-to-BF16 round-to-nearest-even, each finite ordinary interior code has boundaries at the arithmetic midpoints with its two neighboring BF16 values. Each midpoint belongs to the code with even trailing significand bit. Adjacent gaps at a power of two can differ. Signed zero, clipped domain boundaries and any exceptional code must follow the declared writer convention. Put \(I_j=\exp(C_j)\). Assume the observations are feasible.

The exact set \(\mathcal P\), allowing arbitrary selection among equal scores, is specified by

\[
h_j\in I_j,\quad h_1\ge\cdots\ge h_k,\quad
0<p_i\le h_k\ (i\in T),\qquad
\sum_{j=1}^k h_j+\sum_{i\in T}p_i=1 .
\]

Every positive vector satisfying these conditions produces the payload under an admissible resolution of ties, because its log probabilities themselves form logits. If the writer declares a total token priority for equal scores, make the corresponding adjacent-head and cutoff comparisons strict whenever the observed order runs against that priority. An undocumented partition tie policy gives no such additional information. A specified implementation with different global tie behavior may require an explicit replay test at equality.

Close all the interval bounds and strict linear inequalities to obtain \(P\). This gives \(\overline{\mathcal P}=P\): interpolate any point of \(P\) with a single point of \(\mathcal P\), using positive weight on the latter. All strict inequalities then hold. In particular an infeasible input must be detected before taking its closure.

For fixed feasible heads put \(t=h_k\), \(m=1-\sum_j h_j\). List the omitted \(d_i\) as \(d_{(1)}\ge\cdots\ge d_{(n)}\) and \(S_j=\sum_{\ell=1}^j d_{(\ell)}\), \(S_0=0\). For \(0\le m\le nt\), the upper omitted score equals

\[
 H_d(m,t)=
 \min_{0\le j<n}\big\{m d_{(j+1)}+t(S_j-jd_{(j+1)})\big\}.
\]

Indeed, for every \(z\), \(\sum_{i\in T}p_i d_i\le mz+t\sum_{i\in T}(d_i-z)_+\). Fill the largest-scoring coordinates with \(t\), give the next the remainder, and set the others to zero. Taking the cutoff score as \(z\) gives equality, including tied scores and the full-capacity case \(m=nt\). Applying the formula to \(-d\) gives the lower end.

Let \(U(d)\) maximize \(\sum_j h_jd_{i_j}+H_d(m,h_k)\) over the closed head constraints and \(0\le m\le nh_k\). Then the closure of the attainable differences is exactly \([L,U]=[-U(-d),U(d)]\). Convexity gives every interior value and the interpolation argument gives arbitrarily close feasible endpoints. For a left or right endpoint, retain its objective equality and maximize one common slack over all originally strict inequalities, including positivity and excluded cell boundaries. A positive slack certifies attainability. With no strict inequalities, feasibility suffices. Thus \(A\) wins for every compatible teacher precisely when \(U<0\), or \(U=0\) and the upper endpoint is excluded. If \(L<0<U\), two positive teachers with the same payload give opposite rankings, and an intermediate teacher ties. Subtracting two separately bounded absolute KL scores would lose this sharpness.

With exact heads and known subtotals for disjoint omitted groups, apply \(H_d\) separately to each group with its own subtotal and the same cap \(t\). The group contribution is uniquely determined precisely when its mass is fixed at zero or full capacity, or \(d_i\) is constant within it. Indeed a group with interior subtotal admits an equal allocation strictly between zero and \(t\), from which any small transfer between two entries is feasible. Constancy of \(d_i\) means that the two candidates have the same conditional distribution on that group. For a group with interior subtotal this also characterizes when collapsing it into a single category preserves the full KL difference for every tail allocation.

The same reasoning applies to a predetermined weighted mean across positions with nonnegative weights. Under independent row completions add the respective weighted endpoints. A positive-weight endpoint of a finite sum is attained exactly when each positive-weight row attains its corresponding endpoint. Shared model parameters across rows can make this a conservative outer interval.

### 2. A one-dimensional computation for large vocabularies

The prefix formula gives a reduced LP with \(k+1\) head/objective variables and \(n\) supporting inequalities. A scalar dual avoids forming these inequalities. For a mass multiplier \(\lambda\), define \(w_j=d_{i_j}-\lambda\), then add \(\sum_{i\in T}(d_i-\lambda)_+\) to \(w_k\). Partition the ordered heads into runs \(G\) with equal stored BF16 code, each with common closed probability interval \([l_G,u_G]\). Distinct consecutive cells already imply their required weak order. Define

\[
B_G(w)=l_G\sum_{j\in G}w_j
 +(u_G-l_G)\max_{0\le s\le |G|}\sum_{j\text{ in the first }s\text{ of }G}w_j .
\]

Then

\[
U(d)=\min_{\lambda\in\mathbb R}\left\{\lambda+\sum_G B_G(w)\right\}.
\]

Relaxing only total probability, each tail coordinate with \(d_i>\lambda\) takes \(h_k\), hence the adjustment to the last head weight. Within a run, every decreasing vector in the unit cube is a convex combination of prefix indicators, obtained from consecutive coordinate differences. The run maximum therefore has the displayed form. LP duality for the single relaxed equality gives equality with \(U(d)\). This derivation uses the disjoint interiors and common boundaries of exact rounding cells. The primal LP still applies when verified error allowances make adjacent cells overlap.

After one tail sort and prefix sum, a dual evaluation costs \(O(k+\log n)\) time and the sorted input uses \(O(n)\) memory. The convex piecewise linear objective has a minimizer in \([\min_i d_i,\max_i d_i]\) since feasible mass is 1. Its subgradients come from \(1-\text{mass}\) of relaxed optimizers, with tied optimizers giving an interval. Either side of a kink can be bracketed by bisection. Every evaluated multiplier already gives an upper bound, so outward bounds on the arithmetic can certify a sign before convergence. The same construction with \(-d\) gives a lower bound. A floating-point LP optimum alone supplies no rounding-error guarantee.

For exact known heads, an additional check on the cap follows directly. The TV diameter of the closed tail simplex with fixed mass \(m\) is

\[
\min\{m,nt-m,\lfloor n/2\rfloor t\}.
\]

For a set of \(s\) omitted tokens, its largest and smallest possible masses are \(\min(m,st)\) and \(\max(0,m-(n-s)t)\). The difference is \(\min(m,nt-m,st,(n-s)t)\), largest at \(s=\lfloor n/2\rfloor\). Maximizing the set-mass difference gives TV. Nie et al. give the same capped simplex in their normalized observation model, its bound by \(m\), and the disjoint-support condition for attaining \(m\). For a specified checkpoint pair the support function above retains the actual \(d_i\) values. [Nie et al., Section 3.4, Corollary 5](https://arxiv.org/html/2605.10407v1#S3.SS4)

### 3. What the stored self-score can certify

Assume the stored head log probabilities are finite. In real arithmetic, let \(r_{i_j}=\exp(b_j)>0\) on the retained IDs and let \(r_i=r_T>0\) on each omitted ID, with \(r_T\) given by the reader's clamped residual. Define \(R=\sum_i r_i\), \(a_i=r_i/R\). The clamping operation can give \(R\ne1\). The score corresponding to the code's algebra is

\[
 F(p)=\sum_i r_i\log\frac{r_i}{p_i}
     =R\log R+R D(a\|p).
\]

Suppose the reader has a valid upper bound \(\bar F\) for this real statistic. With \(\rho=(\bar F-R\log R)/R\), a compatible teacher belongs to \(D(a\|p)\le\rho\). A negative \(\rho\) contradicts the proposed enclosure. This radius is an observation about this row. Its justification does not use a sampling distribution.

**A sign test requiring only the self-score and the two candidates.** Suppose \(a\cdot d<0<\max_i d_i\). Define

\[
\rho_*=\max_{0\le\beta<1/\max_i d_i}\sum_i a_i\log(1-\beta d_i).
\]

Then \(A\) strictly wins for every positive \(p\) in the reverse-KL ball if and only if \(\rho<\rho_*\). Any single admissible \(\beta\) whose objective exceeds \(\rho\) suffices. With the opposite sign, apply the test to \(-d\). Identical candidates have \(d=0\). For distinct positive normalized candidates both signs occur among the coordinates of \(d\).

For \(p\cdot d\ge0\), Jensen's inequality gives

\[
 \sum_i a_i\log(1-\beta d_i)-D(a\|p)
 \le \log\sum_i p_i(1-\beta d_i)\le0 .
\]

The scalar objective is strictly concave, with positive derivative at zero and derivative tending to \(-\infty\) at its right boundary. Its maximizer solves \(\sum_i a_i d_i/(1-\beta d_i)=0\). Thus \(p_i^*=a_i/(1-\beta d_i)\) has mass 1, satisfies \(p^*\cdot d=0\) and gives equality. For a positive radius excess one can move slightly towards a positive-score teacher and retain feasibility. When \(a\cdot d=0\), the center already ties; when \(a\cdot d>0\), the center violates a uniform \(A\)-win claim. This is an empirical-likelihood/likelihood-robust optimization calculation. The application uses the pre-existing self-score as its radius source. [Wang, Glynn and Ye, 2016](https://web.stanford.edu/~glynn/papers/2016/WangGY16.pdf)

The same calculation yields a bound on the size of the difference. For every \(z>\max_i d_i\),

\[
p\cdot d\le z-\exp\!\left(\sum_i a_i\log(z-d_i)-\rho\right).
\]

Jensen applied to \(p_i(z-d_i)/a_i\) proves the inequality. For nonconstant \(d\) and \(\rho>0\), the infimum over \(z\) is sharp for the ball: the equality distribution has \(p_i\) proportional to \(a_i/(z-d_i)\). Its reverse KL is \(\log\sum_i a_i/(z-d_i)+\sum_i a_i\log(z-d_i)\), continuous and strictly decreasing from infinity to zero by Cauchy–Schwarz. For \(\rho=0\), \(p=a\). Termwise logarithms or `log1p` can be accumulated in a streaming pass without materializing a row of root-finding variables.

A fast way to use both information sources follows from the KL chain rule. Let \(\alpha=\sum_{i\in T}a_i\), \(u\) be uniform on \(T\), and \(w_i=p_i/m\) there. Then

\[
D(a\|p)=D\big((a_H,\alpha)\|(h,m)\big)+\alpha D(u\|w).
\]

Use a scalar reverse-KL upper bound \(B\) for the tail score \(w\cdot d_T\) at radius \(\rho/\alpha\). The desired upper bound is at most \(U(d_H,B\mathbf1_T)\) by Section 2. Even without that optimizer, the directly computable bound \(B+\sum_j\max\{l_j(d_{i_j}-B),u_j(d_{i_j}-B)\}\) follows by expanding the head contribution plus \(mB\). Take the minimum with any payload-only or floor-only upper bound, and apply the same construction to \(-d\) for a lower bound. Discarding the head term in the chain rule can enlarge these bounds. At fixed known heads the sharper conditional radius is \((\rho-D((a_H,\alpha)\|(h,m)))/\alpha\), provided it is nonnegative.

**A joint certificate from the payload and a measured floor.** First suppose the true heads \(h\) are fixed and all cutoff ties are allowed. Let \(X_h=\{x\in[0,t]^n:\sum_i x_i=m\}\), with positive residual \(m\). Write \(F_h(x)=F(h,x)\) and extend it by \(+\infty\) at a zero coordinate. For any attainable finite \(f\), the maximum and minimum of a linear score on \(F_h(x)=f\) are exactly its extremes on \(F_h(x)\le f\).

To prove this, every vertex of \(X_h\) has all but at most one coordinate equal to zero or \(t\), since two interior coordinates could be perturbed in opposite directions. All such vertices are permutations of one vector. Equal omitted weights make \(F_h\) the same at every vertex, equal to its maximum \(F_{\max}(h)\) by convexity. Consider a maximizer on \(F_h\le f\). If it has slack, any improving point in \(X_h\) would improve it after a sufficiently small interpolation, contrary to optimality. It belongs to the maximizing face of \(X_h\). Join it to a vertex of that face. The score stays constant, and continuity up to the vertex (or divergence to infinity) gives a point with \(F_h=f\). Minima follow by reversing the score.

This also handles a closed floor interval \([f_-,f_+]\). At each head keep only \(F_{\max}(h)\ge f_-\) and \(F_{\min}(h)\le f_+\), where \(F_{\min}(h)=F_h(m/n,\ldots,m/n)\) by Jensen. Optimize on \(F_h\le f_+\). An optimizer below \(f_-\) has slack and the same face argument raises its floor to \(f_-\) at constant score. For \(m\le(n-1)t\), a capped-simplex vertex has a zero entry and \(F_{\max}(h)=+\infty\). For \(m>(n-1)t\), evaluate \(F_h\) at the positive vector with \(n-1\) entries \(t\) and the last \(m-(n-1)t\). For one omitted token the slice is a singleton and these formulas agree.

Consequently, if \(m\le(n-1)h_k\) throughout the admissible head range, joint score extrema for an exact floor \(f\) or a closed floor interval come from two convex problems over the ranked payload, with the single additional constraint \(F(p)\le f_+\) (\(f_+=f\) for an exact measurement). A sufficient check is \(1-\sum_j l_j\le(n-1)l_k\), using the individual head lower bounds. In the remaining case the headwise \(F_{\max}(h)\ge f_-\) check is needed for sharpness; dropping it still gives a valid outer interval. Optimize over actual half-open head cells or test attainment separately when an endpoint at zero would change a strict sign. The face argument assumes that tail coordinates can be permuted without a prescribed asymmetric tie rule at the cutoff.

With an exact floor the attainable score set can have holes. At one fixed head and two omitted tokens, fixing their sum and product generally gives just two permutations. To decide exact feasibility of a target score \(s\), intersect the original payload with \(p\cdot d=s\). Its positive part is convex, so \(F\) takes an interval of values there. Check that this range intersects the measured floor interval, with the actual endpoint conventions. A convex minimization gives its lower end. On the closed polytope its upper end is at a vertex, possibly infinite; genuine endpoints must still satisfy excluded inequalities. This is an exact feasibility characterization. The one-dimensional dual above and the convex self-score tests address the cheaper decision of strict separation.

**A three-token example.** Take \(k=1\), \(b_1=-0.5\), \(h=\exp(-0.5)\), \(v=(1-h)/2\), \(a=(h,v,v)\), and \(d=(-0.1,-1,1)\). Such a log likelihood ratio is realizable: choose positive \(q_A\) with \(\sum_i q_{A,i}e^{d_i}=1\) and set \(q_{B,i}=q_{A,i}e^{d_i}\). The terms \(e^{d_i}\) straddle 1. The reported head can be fixed at \(h\), and swapping nearly all of the residual mass between the omitted tokens gives either sign with identical ranked payload.

Now include an exact floor \(f=0.003\), with \(R=1\). Its consistency is witnessed by \((h,v+s,v-s)\), where \(s=v\sqrt{1-\exp(-f/v)}\), and by the swapped version. The reconstructed margin is \(-0.0606531\). The Pinsker allowance \((\max d-\min d)\sqrt{f/2}=0.0774597\) includes a reversal. At \(\beta=0.15\) the sign test gives \(h\log(1.015)+v\log(1-0.15^2)=0.00455331>f\), certifying \(A\) even with unknown true heads. At the fixed head the two true differences are \(-0.109057\) and \(-0.0122495\). These are constructed values, not observations on a checkpoint.

For a second candidate pair with \(d=(0,-1,1)\), the same two teachers have identical ordered head, BF16 value and exact self-score. Their differences are \(2s\) and \(-2s\). Thus even a reader with the additional exact real self-score sometimes has to abstain.

### 4. What a native deployment would need

The real-log-probability model can be instantiated directly by a writer with validated real-log-probability cells. The pinned native writer normalizes and subtracts in FP32 before its BF16 cast. Correct rounding of the final cast alone does not establish inverse cells for the mathematical log probabilities. Even a common FP32 normalization can cause distinct logits to become tied after subtraction. Given a certified \(|\widehat\ell_i-\log p_i|\le\eta\) on the row, enlarge both logarithmic cell limits by \(\eta\) and replace an unverified order comparison by \(p_{\rm later}\le e^{2\eta}p_{\rm earlier}\). These linear constraints safely cover the original teacher; their simultaneous attainment requires separate analysis. If the exact ranks are independently available, their original inequalities remain valid.

The production self-score uses FP32 reductions and subtractions over full logits. A half ULP of the stored scalar bounds at most a final correctly rounded operation and does not cover the preceding calculation. To attach a mathematical sign certificate to such a shard, use a valid enclosure for the real \(F(p)\) including reconstruction and native arithmetic, or let a writer compute and store an outward upper bound using a validated implementation. The upper bound alone suffices for the sign test. A float64 replay and a tolerance chosen from observed discrepancies can measure agreement, but do not guarantee that other positions meet that tolerance. When using the clamped reader, derive \(r\) from its declared convention and account for \(R\) as above.

The accompanying small checks compare the scalar dual against full-dimensional vertex enumeration, enumerate tail TV diameters, and verify the three-token example and an exact floor attained on an optimal face with slack. [Reproducible checks](../tests/rank_cert_theory.py)

## Position among existing results

- **Ranked censored distributions.** Nie et al. explicitly treat normalized top-\(k\) heads and the rank cap. Their main target is recovery of the teacher, including TV diameters and minimax KL. The exact-known-head allocation here follows by optimizing a linear score on their capped simplex. Ranked BF16 cells, pair-specific margins and conditioning on a stored self-score add distinct questions. [Nie et al., Sections 3–4](https://arxiv.org/html/2605.10407v1)
- **Optimization.** Linear resource allocation over a capped simplex, vertices of an order polytope, and reverse-KL robust expectation have established derivations. The prefix dual uses the actual BF16 runs and couples their final entry to the tail. The floor-level argument uses symmetry of the omitted weights and the single vertex orbit to decide when the observed lower floor can be dropped without changing support values. The targeted search through December 6, 2026 did not establish priority for these specializations. [Stanley, Corollary 1.3](https://math.mit.edu/~rstan/pubs/pubfiles/66.pdf) · [Wang, Glynn and Ye](https://web.stanford.edu/~glynn/papers/2016/WangGY16.pdf)
- **Quantization comparisons.** In llama.cpp PR #4739, a Phi-2 Q4 comparison kept its ordering at full vocabulary and at top \(10{,}000,1000,100,40\), after selecting and renormalizing both distributions on the reference IDs. The *Optimal Formats for Weight Quantisation* study instead aggregates all tail probabilities into one class, with \(k=128\). Both procedures can be used alongside a full score on the same rows to measure how often a sparse comparison changes a decision. [Original PR comment and table](https://github.com/ggml-org/llama.cpp/pull/4739#issuecomment-1880156804) · [Optimal Formats, Appendix E, Table 2 and top-\(k\) metric](https://openreview.net/pdf?id=CEyraGEtcW#page=24)
- **Distillation.** Sparse Logit Sampling evaluates sparse teacher targets for training and studies gradient bias and variance. The present reader receives both future full candidates and evaluates an existing reference on fixed inputs. [Anshumann et al., ACL 2025](https://aclanthology.org/2025.acl-long.885/)

The one-parameter minimum reverse-KL cost of moving the expectation of a bounded variable across a specified mean is already the formula of Honda and Takemura (2015), Proposition 1, after pushing the distribution forward by the likelihood-ratio statistic and rescaling its upper endpoint. The extra structure used here consists of the ordered quantized head, normalization and de-clamping of the physical field, and the tail floor equality with possible nonattainment at cell boundaries. [Honda and Takemura, p. 3725](https://jmlr.org/papers/v16/honda15a.html)
