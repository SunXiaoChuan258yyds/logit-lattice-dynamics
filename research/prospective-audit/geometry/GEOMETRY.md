# Pairwise forward-KL gaps from a rounded top-K teacher

All results concern a single finite vocabulary with finite logits. Documents and panels average the resulting signed gaps. No model outputs from the new panels enter this note.

## What the packet records

Write $p=\operatorname{softmax}(z)$, $q_j=\operatorname{softmax}(v_j)$, $H$ for the $K$ top teacher tokens under the writer's tie rule, and $T$ for the complement. The reader knows every $v_j$, $H$, and the floors $\ell_i=h\lfloor p_i/h\rfloor$ for $i\in H$. Exact heads correspond to $\ell_i=p_i$, $h=0$. Let
$$
m=p(T),\quad \delta=\sum_{H}(p_i-\ell_i),\quad M=1-\sum_H\ell_i=m+\delta,\quad
d=v_b-v_a,\quad \bar v=J^{-1}\sum_j v_j .
$$
Then $0\le\delta<Kh$ for $K,h>0$, and $\delta=0$ for exact heads. Write $\operatorname{osc}_S f=\max_S f-\min_S f$, assigning zero to an empty or singleton set. The sign convention throughout is $G=D(p\Vert q_a)-D(p\Vert q_b)=E_p[\ln(q_b/q_a)]$. Positive $G$ favors candidate $b$.

For $n=|T|>0$ and a nonempty head, use
$$
u=\min_{i\in H}\ell_i+h,\qquad c=\max(u,M/n).
$$
With no head take $c=1$. For a positive reference tail $r$ of total mass one define $W_x(r)_i=\min(c,\lambda r_i)$ with $\sum_T W_x(r)_i=x$. For $0\le x\le nc$ the vector exists and is unique by continuity and monotonicity, including $x=nc$ when it is constantly $c$. One choice of an unbounded family of valid multipliers at saturation suffices. For the geometric reader set $r=\operatorname{softmax}_T(\bar v)$, $\widehat p_i=\ell_i$ on $H$, and $\widehat p_T=W_M(r)$. The higher cap $M/n$ is needed only if the individual floors leave more mass than fits under $u$. It preserves the head floors and gives a point forecast. Only the tighter packet constraints on the unknown *true* probabilities should be used for a physical certificate. For example, at $p=(.34,.34,.32)$, $K=2,h=.2$, one gets $M=.6>u=.4$.

## Error bound with an upper-edge cutoff

For $\widehat G=E_{\widehat p}[\ln(q_b/q_a)]$,
$$
 |\widehat G-G|
 \le m\,\operatorname{osc}_T d\,
       \tanh\!\left(\frac{\operatorname{osc}_T(\bar v-z)}4\right)
       +\delta\,\operatorname{osc}_{H\cup T}d
 \le m\,\operatorname{osc}_T d\,
       \tanh\!\left(\frac{\operatorname{osc}_T(\bar v-z)}4\right)
       +Kh\,\operatorname{osc}_{H\cup T}d .
$$

**Proof.** Suppose $n>0$, put $s=p_T/m$, and use the same cap $c$ at masses $m$ and $M$. Every true tail entry lies below or at $c$, since $p_i\le\min_H p\le u$ when the head is nonempty and $c=1$ otherwise. Thus $W_m(s)=ms$, including ties across the cutoff. For fixed $r$, $W_x(r)$ increases coordinatewise with $x$. For probability vectors $r,s>0$ and fixed $m$, we also have
$$
 \operatorname{osc}_T \ln[W_m(r)/W_m(s)]
 \le \operatorname{osc}_T\ln(r/s).
$$
Indeed, at each coordinate the ratio of the truncated values lies between 1 and the ratio of the two untruncated scaled values. If the two outputs differ, their equal total masses force both ratios above and ratios below 1. Thus the full interval of untruncated scaled ratios straddles 1 and contains all the truncated ratios. The factors of proportionality disappear in the log oscillation.

For probability vectors $P,Q>0$, put $l=\min_i P_i/Q_i$, $b=\max_i P_i/Q_i$. If $l<b$, convexity of $(x-1)_+$ gives
$$
 \tfrac12\|P-Q\|_1
 \le\frac{(b-1)(1-l)}{b-l}
 \le\frac{\sqrt{b/l}-1}{\sqrt{b/l}+1}
 =\tanh\!\left(\frac{\operatorname{osc}\ln(P/Q)}4\right).
$$
The second inequality maximizes the preceding expression at $l=1/\sqrt{b/l}$ for fixed $b/l$. The case $l=b$ gives $P=Q$. For bounded $d$, the expectation difference is at most its oscillation times half the $L^1$ distance. Applying this to $W_m(r)/m$ and $s$ proves the first term. For the other term, $W_M(r)-W_m(r)$ is coordinatewise nonnegative with sum $\delta$, while replacing $p_H$ by $\ell_H$ subtracts precisely $\delta$. The change in the expectation over this transfer has absolute value at most $\delta\operatorname{osc}_{H\cup T}d$. The log normalizers of $q_a,q_b$ cancel in expectation differences. This proves the bound.

When $T$ contains one token, the conditional part vanishes. For an empty tail, a distribution supported on the floors need not sum to one. Take any feasible head completion inside the bins, for instance $\widehat p_i=\ell_i+\delta/K$, with $\delta=1-\sum_H\ell_i$. Two such completions have half-$L^1$ distance at most $\delta$. Exact heads then give the exact gap. A scalar forecast clipped to any closed interval containing the true gap has no larger absolute error.

**Sharpness and observable inputs.** Take inactive caps, exact heads and two tail symbols. Choose $s=(1/(1+e^{E/2}),e^{E/2}/(1+e^{E/2}))$ and let $r$ have the opposite order. Their log-ratio oscillation is $E$ and their total variation is exactly $\tanh(E/4)$. Choose $d$ with its two extrema there and realize it by taking $v_a=\bar v-d/2,\ v_b=\bar v+d/2$. A head with mass $>1/2$ makes the cap inactive. This attains the entire first term and its local coefficient $1/4$. For the rounding term, give each of $K$ heads probability $A-h^2$ for a fixed $1/(K+1)<A<1/K$, one remaining token the rest, and take $h=A/(k+1)$ with $k$ large. Every head loses $h-h^2$. The head indicator as $d$ gives error $K(h-h^2)$, with zero conditional error and $\operatorname{osc}d=1$.

If $\operatorname{osc}_T(\bar v-z)\le B$, the known mass $M$ can replace $m$ to obtain a computable bound conditional on that assumption. In general the packet cannot validate $B$. Take the same head mass .6 and the two completions $(.6,.4-\eta,\eta)$, $(.6,\eta,.4-\eta)$, $0<\eta<.2$. The candidates $v_a=(0,-t/2,t/2)$, $v_b=-v_a$ have equal normalizers and identical visible predictions under the two teachers. The true gaps have opposite signs and magnitude $(.4-2\eta)t$. Thus a visible inter-candidate contrast of order $t$ permits order-$t$ error. Specific packet constraints can still yield instancewise guarantees by optimizing the linear gap over all admissible completions. The latent bound controls $O(t^2)+O(Kht)$ when the pair range on the vocabulary and the teacher–consensus tail oscillation are both $O(t)$. For fixed precision the rounding term need not be quadratic as $t$ tends to zero.

Using the *lower* end of the cutoff bin can violate the proposed bound even if filling succeeds. Take $K=1,h=.1$, $p_H=.15$, four tail entries .149 and six entries $.254/6$. Let $d$ indicate the four large tail entries and $v_a=z-d/2,\ v_b=z+d/2$. The mean logits equal the teacher's. With a cap of .1, the reader places at most .4 on a true mass of .596. Its gap error is at least .196, while the proposed right side is .1.

## What exact coarsening already gives

Let $\pi$ keep each head symbol separate and merge the tail into one symbol. Define $G_{\rm grp}=D(\pi p\Vert\pi q_a)-D(\pi p\Vert\pi q_b)$. Conditional tail candidates are $r_j=q_{j,T}/q_j(T)$. The chain rule gives
$$
 G-G_{\rm grp}=m\{D(s\Vert r_a)-D(s\Vert r_b)\}.
$$
For $e_j=v_j-z$, $D(s\Vert r_j)=\ln E_s e^{e_j}-E_s e_j\in[0,(\operatorname{osc}_T e_j)^2/8]$. This follows by integrating the second derivative of $\ln E_s e^{t e_j}$, a variance bounded by $(\operatorname{osc}_T e_j)^2/4$. Consequently
$$
 |G-G_{\rm grp}|\le \frac m8\max_{j=a,b}(\operatorname{osc}_T e_j)^2 .
$$
The constant is asymptotically attained by a uniform binary tail with one candidate exact and the other tilted symmetrically. Replacing the exact coarsened head/mass by $(\ell_H,M)$ adds at most $\delta\operatorname{osc}d$. In fact the effective tail log ratio $\ln(q_b(T)/q_a(T))$ lies between the smallest and largest tail log ratios. Individual coarsened KLs are lower bounds, but the sign of their pairwise difference need not agree with the full gap.

With $v_j=z+t w_j$, exact heads and strictly inactive caps at $t=0$, the leading terms are
$$
 \widehat G-G=m t^2\operatorname{Cov}_s(\bar w,w_b-w_a)+O(t^3),\qquad
 G_{\rm grp}-G=\frac{m t^2}{2}
 \{\operatorname{Var}_s(w_b)-\operatorname{Var}_s(w_a)\}+O(t^3).
$$
These follow by differentiating the finite softmax and the preceding log moment-generating function. The former coefficient vanishes when $\bar w$ is constant on the tail, the latter when the pair has equal conditional tilt variance. A strict inequality between the absolute coefficients determines which has smaller error for all sufficiently small positive $t$. Either coefficient may vanish.

If the entire library contains only $a,b$, exact heads and an inactive cap give a *visible* third-order comparison. Put $F(u)=\ln\sum_{T}\exp(\bar v_i+u d_i)$. The geometric-minus-grouped gap equals $m\{F'(0)-[F(1/2)-F(-1/2)]\}$. Under the tilted law $F'''(u)$ is the third central moment of $d$, whose absolute value is at most $\operatorname{osc}_T d$ times the variance, hence at most $(\operatorname{osc}_T d)^3/4$. Taylor expansion at zero gives
$$
 |\widehat G-G_{\rm grp}|\le m(\operatorname{osc}_T d)^3/96 .
$$
The midpoint calculation requires an inactive cap. For instance, let $p=(.4,.4,.2)$ and let the tie rule keep the first token. Set $q_a=p$, keep $q_b(H)=.4$, and tilt its conditional tail $s=(2/3,1/3)$ by $e^{tu}$ with $u=(1,0)$ and $t>0$. Exact head mass gives $c=.4$. The cap restores the geometric tail to $s$, so $\widehat G=G=-.6[\ln E_s e^{tu}-tE_su]$ is of order $t^2$ while $G_{\rm grp}=0$. Additional candidates can change the pool at first order, as in the next examples.

## Two strict sign reversals at arbitrarily small perturbation

Use $p=(1/2,1/4,1/4)$, $K=1$, exact stored head (also obtainable on any grid with $1/2$ as a tick), and $t>0$. Describe each candidate by its head mass and a scalar $x$ with conditional tail $\operatorname{softmax}(x,-x)$. Write $\sigma(t)=1/(1+e^{-t})$. The true risk of $(u,x)$ is $D_{\rm Ber}(1/2\Vert u)+\frac12\ln\cosh x$. All caps are inactive.

| Family | $a$ | $b$ | Third candidate |
| --- | --- | --- | --- |
| Geometric recovers the sign | $(1/2,t)$ | $(\sigma(t),0)$ | $(1/2,-t)$ |
| Grouped recovers the sign | $(1/2,t)$ | $(\sigma(t),-t)$ | $(1/2,-3t)$ |

In the first family the consensus tail is exactly uniform. Thus
$$
 G=\widehat G=\tfrac12\ln\cosh t-\ln\cosh(t/2)>0,\qquad
 G_{\rm grp}=-\ln\cosh(t/2)<0 .
$$
Indeed $\cosh t=2\cosh^2(t/2)-1>\cosh^2(t/2)$. The arithmetic mixture also gives the exact tail in this family. In the second family the two omitted conditional KLs are equal and the consensus scalar is $-t$. Thus
$$
 G=G_{\rm grp}=-\ln\cosh(t/2)<0,\qquad
 \widehat G=-\ln\cosh(t/2)+t\tanh t>0 .
$$
The last inequality follows by integrating the increasing function $\tanh x$ on $[0,t/2]$. Both examples concern a signed pair gap. They impose no fixed material-effect threshold as $t\to0$.

There is also a two-candidate example with opposite strict signs at third order, on exactly the same packet for two possible teachers. Keep the true head mass $1/2$. Put $s=(3/4,1/4)$, $u=(1,0)$ and $F(t)=\ln[(1+3e^t)/4]$. Choose the tail conditionals of $a,b$ proportional to $s e^{-tu}$, $s e^{tu}$, respectively, and their head masses $\sigma(t),\sigma(t+t^2/32)$. The geometric tail equals $s$ and
$$
 G_{\rm grp}=\ln\cosh(t/2)-\ln\cosh[(t+t^2/32)/2]=-t^3/128+O(t^4).
$$
For the teacher with conditional tail $s$, the geometric reader is exact. The difference between the true and grouped gaps is
$$
 \tfrac12[2tF'(0)-F(t)+F(-t)]=t^3/64+O(t^5),
$$
since $F'''(0)=-3/32$. The true gap is positive for all sufficiently small $t>0$. For a second teacher with the same stored head, take the first conditional tail probability to be $[F(t)-F(-t)]/(2t)$. This is an average of $F'(x)\in(0,1)$ and tends to $3/4$. Its conditional contribution to the true gap is exactly zero, so the grouped reader is exact and the true gap is negative. Both teachers have the same unique top token.

## Geometric and arithmetic pooling

The geometric conditional pool is the restriction and renormalization of the usual logarithmic opinion pool. The arithmetic reader uses full probabilities $q_j$, averages them, then conditions on $T$. Let $D=\operatorname{osc}_T d$ and $R=\max_{i\in T}\operatorname{osc}_{j}\ln q_j(i)$, both visible. For each token,
$$
 0 \le \ln\!\left(J^{-1}\sum_j q_j(i)\right)-J^{-1}\sum_j\ln q_j(i)
 \le R^2/8 .
$$
This is the same log moment bound, now over candidate IDs. The conditional raw pools therefore have log-ratio oscillation at most $R^2/8$. Applying the common-cap argument at mass $M$ gives
$$
 |\widehat G_{\rm arith}-\widehat G|\le M D\tanh(R^2/32).
$$
This comparison allows active caps, exact ties and rounded heads. If the candidates differ by $O(t)$ in full pairwise logit oscillation, $R=O(t)$ because each log partition difference lies between the extreme coordinate differences. The two scores then differ by $O(t^3)$ regardless of the hidden teacher. Candidate agreement alone gives this reader-to-reader conclusion, while a second-order reader-to-truth conclusion needs additional information about the teacher.

## Scope of prior work

- Heskes, *Selecting Weighting Factors in Logarithmic Opinion Pools*, equations (1)–(2), identifies the normalized geometric mean with the minimizer of average reverse KL to the individual experts. Equal-weight mean logits are exactly that construction. [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/1997/file/59f51fd6937412b7e56ded1ea2470c25-Paper.pdf)
- Cohen and Fausti, *Hyperbolic contractivity and the Hilbert metric on probability measures*, Theorem 5.1 and Corollary 5.2.1, give the sharp total-variation bound by the hyperbolic tangent of one quarter the log-ratio oscillation. Their TV norm is twice the convention used here. [Author manuscript](https://arxiv.org/pdf/2309.02413#page=26)
- Cover and Thomas, *Elements of Information Theory*, second edition, Theorem 2.5.3, gives the conditional-KL identity for the grouped reader. The bounded log moment estimate used for its quadratic control is Hoeffding's lemma. [Wiley, Chapter 2](https://onlinelibrary.wiley.com/doi/10.1002/047174882X.ch2) · [Hoeffding, 1963](https://doi.org/10.1080/01621459.1963.10500830)
- Nie et al., *Identified-Set Geometry of Distributional Model Extraction under Top-K Censored API Access*, §4.2, Definition 9 and Theorem 10, already use a reference bound on censored logits and allocate tail mass in proportion to reference-informed upper bounds. Their interface exposes raw retained logits. Their goal is worst-case distributional recovery. They explicitly discuss the unobservability of censored-token compliance. This note uses normalized, downward-rounded head probabilities and a fixed linear ranking contrast. [Author manuscript](https://arxiv.org/pdf/2605.10407#page=5)
- The public qeval implementation uses top teacher tokens plus a residual bucket. The mlx-kld reader documents uniform allocation of unstored teacher mass. Sparse Logit Sampling studies teacher-side compression with the different objective of training a student. [qeval](https://github.com/ErikWestring/llm-quantization-quality-eval) · [mlx-kld](https://github.com/asher/mlx-kld) · [ACL 2025](https://aclanthology.org/2025.acl-long.885/)

The references were checked on 2026-12-07 by formula, problem and application. Log pooling, Hilbert-to-TV comparison, coarsened relative entropy and their quadratic rates are established results or direct substitutions. The calculations here track their constants through the actual rounded/capped interface, compare the two pooling controls, and supply decision counterexamples. Any claim of practical improvement still depends on the frozen equal-byte tests.


## Reproduce the synthetic checks

From the repository root run `python -B research/prospective-audit/geometry/check_geometry.py`. The script exhausts binary contrasts on a four-coordinate packet grid, exercises active caps and capacity fallback, checks the strict examples, and inverts the finite-population bounds in [Random risk intervals](RANDOM_RISK.md).
