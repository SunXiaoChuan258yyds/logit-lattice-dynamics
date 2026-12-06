# How straight-through training changes the cost of rounding logits

Consider one categorical prediction with $K\ge2$ possible outcomes and target probabilities $\pi$. If the logits are held fixed, the expected extra log loss from a uniformly shifted rounding grid stays bounded as the grid widens. If training adapts the logits to that grid, the expected loss per draw can grow linearly with its width. At the adapted equilibrium the probabilities averaged over rounding are exactly $\pi$. The distinction concerns when the probabilities are averaged and which logits are being evaluated.

## Model and losses

Let $s_i(z)=e^{z_i}/\sum_j e^{z_j}$ and $\ell(z;\pi)=\ln\sum_j e^{z_j}-\pi^\top z$. On each forward pass use a single $U$, uniform on $[0,1)$ and independent of the target, for the whole row of logits. With $h>0$ put

$$
Q_U(x)=h\lfloor x/h+U\rfloor,\qquad q_i(z)=\mathbb E_U s_i(Q_U(z)).
$$

Here $Q_U$ acts coordinatewise using that same draw. Subtracting the dither as a common offset gives identical probabilities. Adding any constant to every unrounded logit leaves the distribution of the rounded probabilities invariant, by translating $U$ modulo one. We evaluate three quantities,

$$
R_h(z)=\mathbb E_U\ell(Q_U(z);\pi),\qquad
M_h(z)=-\sum_i\pi_i\ln q_i(z),\qquad L(z)=\ell(z;\pi).
$$

They measure respectively the log loss of one randomized forward pass, the log loss after averaging its probability predictions, and the log loss of the unrounded logits. Unless indicated otherwise, $\pi_i>0$ for every $i$ and $K,\pi$ are fixed. With a parameter per logit, identity straight-through derivative and ordinary gradient descent, the **population** update is

$$
T_i(z)=z_i+\eta\bigl(\pi_i-q_i(z)\bigr).
$$

This update integrates the randomness in the gradient at the current parameters. A finite-batch stochastic training trajectory has this conditional mean increment under independent sampling. Its unconditional mean trajectory need not follow $T$.

## Theorem 1. The mean rounded prediction has an explicit inverse

For every $h>0$, $q$ maps logits modulo a common shift bijectively onto the interior of the probability simplex. To invert it at $\pi$, put $b=e^h$ and

$$
m_i=\lfloor\ln(\pi_i)/h\rfloor,\qquad a_i=b^{m_i},\qquad r_i=\pi_i/a_i .
$$

Temporarily reorder indices by decreasing $r_i$, which can differ from their order by $\pi_i$. Set $A=\sum_i a_i$, $Z_j=A+(b-1)\sum_{i\le j}a_i$ for $1\le j<K$. Define

$$
w_j=\frac{Z_j(r_j-r_{j+1})}{b-1}\quad(j<K),\qquad
w_K=\frac{A(br_K-r_1)}{b-1}.
$$

A solution, in this ordering, is

$$
z_i^*=hm_i+h\sum_{j=i}^{K-1}w_j .
$$

Restore the original order to obtain logits for the original classes. Equal residual ratios may be ordered either way.

**Proof.** The $r_i$ belong to $[1,b)$, so all the displayed weights are nonnegative and $w_K>0$. Consider the $K$ probability vectors $v^j_i=a_i b^{\mathbf1\{i\le j\}}/Z_j$ for $j<K$ and $v^K_i=a_i/A$. Direct substitution gives

$$
\frac{\sum_j w_jv_i^j}{a_i}
=\frac{w_K}{A}+\sum_{j<K}\frac{w_j}{Z_j}
+(b-1)\sum_{i\le j<K}\frac{w_j}{Z_j}=r_i.
$$

Consequently $\sum_jw_jv^j=\pi$ and $\sum_jw_j=1$. The fractional parts of $z_i^*/h$ are the decreasing tail sums of the $w_j$, $j<K$. A common uniform threshold rounds up exactly the first $j$ entries with probability $w_j$, with probability $w_K$ of rounding none up. The mixture above therefore equals $q(z^*)$.

For uniqueness, translate a second solution $z'$ to make $z\le z'$ coordinatewise with equality at some index $i$. If an inequality is strict at $j$, monotonicity and unbiasedness give $Q_U(z_j)<Q_U(z'_j)$ with positive probability. The numerator of class $i$ is identical on both rows for every draw, while the denominator for $z'$ is never smaller and is sometimes strictly larger. Thus $q_i(z)>q_i(z')$, a contradiction. Finite softmax probabilities are all positive, so no finite point maps to a target on the boundary. ∎

### Global convergence of the mean update

For $0<\eta<h$, all iterates converge to the unique representative of $z^*$ with the starting sum of logits. For a single coordinate increased by $d\le h$, the rounded coordinate changes on a set of phases of probability $d/h$. A softmax probability changes by at most one there. Splitting a larger increment into parts shows that $q_i$ is $1/h$-Lipschitz in each coordinate. It increases in its own coordinate and decreases in the others. Hence each $T_i$ is increasing in all coordinates and strictly increasing in its own, with own-coordinate increment at least $(1-\eta/h)d$.

Let $u=z^*+\max_i(z_i-z_i^*)\mathbf1$. If $z$ is not a translate of $z^*$, every coordinate of $T(z)$ is strictly below $u$. Where $z_i<u_i$, this follows by strict increase in the own coordinate and $T(u)=u$. Where $z_i=u_i$, the strict denominator comparison in the proof of Theorem 1 gives $q_i(z)>q_i(u)$. The corresponding lower comparison is strict as well. The range of $z-z^*$ thus strictly contracts at each nonstationary iterate. Centering fixes the sum, so the orbit lies in a compact set. Were its limiting range positive, a convergent subsequence and continuity of $T$ would give a point whose range is unchanged in one step, contradicting strict contraction. The range tends to zero.

## Theorem 2. A sharp threshold and a rank-dependent response

In this section order $\pi_1\ge\cdots\ge\pi_K$, and write $d_j=z_j-z_{j+1}$, $\delta_j=\pi_j-\pi_{j+1}$, $P_j=\sum_{i\le j}\pi_i$. The equilibrium fits within a single grid spacing if and only if

$$
h\ge\ln(\pi_1/\pi_K).
$$

Throughout this regime,

$$
d_j^*=h\left(j+\frac{K}{e^h-1}\right)\delta_j,\qquad 1\le j<K .
$$

**Proof.** Order is preserved by $q$: swapping two entries with unequal logits strictly swaps the order of their probabilities after phase averaging. For $z_1-z_K\le h$, use translation invariance to set $z_K=0$. A draw rounds up the first $j$ entries with probability $d_j/h$, leaving all entries equal with the remaining probability. Only the split after $j$ distinguishes entries $j$ and $j+1$. Therefore

$$
q_j(z)-q_{j+1}(z)=\frac{d_j}{h}\frac{e^h-1}{j e^h+K-j}.
$$

These differences and the unit total determine $q$. At equilibrium they give the stated gaps. Their sum divided by $h$ is

$$
1-K\pi_K+\frac{K(\pi_1-\pi_K)}{e^h-1},
$$

which is at most one exactly at the claimed threshold. Equality means the tied-all state has probability zero. ∎

Starting from equal logits, put $A_j=j+K/(e^h-1)$. If $0<\eta\le hA_1$, the mean update in this chamber gives

$$
d_j(n)=hA_j\delta_j\left[1-\left(1-\frac{\eta}{hA_j}\right)^n\right].
$$

Indeed, the gap update is $d_j(n+1)=d_j(n)+\eta(\delta_j-d_j(n)/(hA_j))$. Its solution increases to $d_j^*$, so the order and the single-spacing condition used in the derivation hold for every iterate. The continuous-time relaxation constant is $hA_j$. In discrete time the exact per-step factor is the one displayed above. For $\eta/(hA_j)$ small, the relaxation takes about $hA_j/\eta$ updates. Distinguishing two tied target probabilities requires no equilibrium gap.

## Theorem 3. Log loss at equilibrium and at finite horizons

Let $m$ be the multiplicity of the largest target probability, set $\pi_{K+1}=0$, and define

$$
\alpha_j=j(\pi_j-\pi_{j+1})\quad(1\le j\le K),\qquad
C(\pi)=\sum_{j<K}\alpha_j(1-P_j).
$$

The $\alpha_j$ are the classical weights expressing a decreasing mass function as a mixture of uniforms on its initial segments. This representation is recorded in the opening equations of Jankowski and Wellner. [Original paper, §1](https://sites.stat.washington.edu/jaw/JAW-papers/jaw-jankowski-ejs.09.pdf)

As $h\to\infty$, at the equilibrium of Theorem 1,

$$
\begin{aligned}
M_h(z^*)&=H(\pi),\\
R_h(z^*)&=hC(\pi)+\sum_{j=1}^{K}\alpha_j\ln j+o(1),\\
L(z^*)&=hC(\pi)+\ln m+o(1).
\end{aligned}
$$

For a nonuniform, strictly positive target, $C(\pi)>0$. The two diverging losses have the **same linear coefficient**. For uniform $\pi$ all three losses are $\ln K$ for all spacings.

**Proof.** The first equality follows from $q(z^*)=\pi$. Within the coarse regime the probability of a split after $j<K$ equals $u_j=A_j\delta_j$, and $u_K=1-\sum_{j<K}u_j$. These probabilities converge to $\alpha_j$ with errors $O(e^{-h})$. If the first $j$ logits round up, the conditional loss is

$$
h(1-P_j)+\ln\bigl(j+(K-j)e^{-h}\bigr).
$$

With all logits equal it is $\ln K$. Averaging yields the formula for $R_h$. For clean logits, write

$$
L(z^*)=\sum_{j<K}d_j^*(1-P_j)+\ln\sum_i e^{z_i^*-z_1^*}.
$$

The first term equals $hC(\pi)+O(he^{-h})$. Exactly $m$ terms in the final sum equal one and the rest decay exponentially when $m<K$. Strict positivity of the slope follows because some $\delta_j>0$ and every $P_j<1$ for $j<K$. ∎

For fixed $\eta>0$, start at equal logits and let $h\to\infty$ with $n\eta/h\to t\in[0,\infty)$. The gap solution and the exact conditional loss yield the whole growth curve

$$
\frac{R_h(z(n))}{h}\ \longrightarrow\
\sum_{j<K}\alpha_j(1-P_j)(1-e^{-t/j}).
$$

At equilibrium, the probability that a random target lies below a nontrivial split tends to $C(\pi)$. On that event its loss is $h+O(\ln K)$. This probability can stay strictly positive. Holding the logits fixed while increasing $h$ gives a different limit.

### The actual optimum on the grid

For every $h$, $\min_z R_h(z)=\min_{g\in h\mathbb Z^K}\ell(g;\pi)$. Each draw gives a lattice point and every lattice point is unchanged by rounding. The discrete minimum exists for a positive target: modulo common shifts, a bounded sublevel set has bounded logit range since its loss is at least $\min_i\pi_i$ times that range.

The uniform lattice prediction is optimal precisely when for every $j<K$,

$$
hP_j\le\ln\bigl(1+(j/K)(e^h-1)\bigr).
$$

Necessity follows by raising precisely the top $j$ coordinates of the zero vector by $h$. For sufficiency, sort any candidate logits in the same order as $\pi$ by rearrangement. Up to translation that candidate is built from zero by successive increments of $h$ on nested initial segments. At any intermediate sorted state the softmax assigns at least $j/K$ to its top $j$ classes. Raising those $j$ coordinates changes the loss by $\ln(1+(e^h-1)\sum_{i\le j}s_i)-hP_j$, which the displayed inequality makes nonnegative. In particular, $h\min_i\pi_i>\ln K$ suffices for strict optimality of the uniform prediction, since every nonconstant lattice vector then incurs loss at least $h\min_i\pi_i>\ln K$.

At a spacing satisfying these latter strict conditions, every nontrivial split from the equal-logit state costs more than $\ln K$. If the starting logits are equal and the single-spacing condition and gap step-size condition hold, the trajectory progressively assigns more probability to such splits for each positive $\delta_j$. Its draw-averaged training loss therefore increases with training, strictly at each finite step for nonuniform $\pi$ and $0<\eta<hA_1$.

## Fixed logits and strong rounding

Put $p=s(z)$, $D=\max_i z_i-\min_i z_i$ and $p_{\max}=\max_i p_i$. At fixed $z$, for every $\pi$ and every $h$,

$$
0\le R_h(z)-L(z)\le\ln(K p_{\max}).
$$

Convexity and unbiasedness give the lower bound. Pointwise preservation of ranks gives $\mathbb E\max_i Q_U(z_i)=\max_i z_i$. Now use $\ln\sum_i e^{x_i}\le\max_i x_i+\ln K$. These bounds also hold for other unbiased scalar quantizers that preserve order for every random draw.

For $h\ge D$, translate to $z_K=0$ and order the logits decreasingly. A split after $j$ has probability $d_j/h$. The same calculation as in Theorem 3 gives

$$
R_h(z)-L(z)=\ln(Kp_{\max})+
\frac1h\sum_{j<K}d_j\ln\frac{j+(K-j)e^{-h}}{K}.
$$

Thus the bound is attained in the limit. With probability $1-D/h$ all logits round together and the realized log loss is $\ln K$. More precisely, if also $h>2\ln K$, then for a fixed target $y$ the probability that its realized loss exceeds $h/2$ is exactly $(\max_i z_i-z_y)/h$. A target on the upper side of a split has loss at most $\ln K$, and a target on the lower side has loss at least $h$. This rare-event contribution to the fixed-logit mean does not describe the adapted equilibrium of Theorem 3.

Among couplings with the same coordinatewise adjacent-rounding marginals, the common threshold minimizes expected cross-entropy at fixed $z$. This is an application of the classical convex-order maximum of the comonotone sum. Take $X_i=e^{Q_i}$ and apply that result to the convex function $u\mapsto-\ln u$. The label-linear part has the same expectation for every coupling. [Kaas et al., Theorem 6](https://jandhaene.org/wp-content/uploads/2025/10/2002-kaas-dhaene-vyncke-goovaerts-denuit.pdf)

## Scope and observable distinctions

* **Independent rounding.** For two equal logits with half-grid fractional parts, independent rounding yields unequal logits with probability $1/2$. The shared threshold always gives equal logits. For $\pi=(1/2,1/2)$ independent rounding still fits the aggregate target by symmetry, but raises the draw loss from $\ln2$ by $\tfrac12\ln\cosh(h/2)$. This also shows how grid origin becomes consequential under independent rounding.
* **Representation sharing.** For affine logits $z_\theta(x)$ the expected parameter increment depends on the average of $D_\theta z_\theta(x)^\top[\pi(x)-q(z_\theta(x))]$. Its vanishing can allow nonzero residuals that cancel between contexts or project to zero. The inverse, relaxation times and loss slope above describe freely trainable logits. With a zero-probability class there is no finite equilibrium for all coordinates. An empirical one-hot target at a unique context and exact tokenizer support restrictions are practical examples.
* **Native BF16.** With a common additive offset, rounding to nearest on one fixed-width binade can be modeled by a common phase if the fractional offset relative to the grid is uniform conditional on the relative logits and target. A deterministic offset does not supply this distribution. Binade crossings, operand rounding and matrix accumulation introduce further differences. Postulating a fresh uniform phase can be tested against held-out paired rows and cannot be inferred from growing logit RMS alone.
* **Published pretraining.** Chen et al. §3.4 and Figures 6–7 compare native and FP32 head computation on the same hidden states, including the GEMM. Appendix C.1, Figure 18 connects the magnitude of the mean to numerical error. Appendix C.4, Figures 21–22 checks the effect of a corrected softmax. The reported aggregate curves lack the per-context, conditional targets and phase observations required to identify the present relaxation law. Chatelain and de Oliveira Castro §5.2–5.3 and Figure 7 measure and analyze a complementary local drift/variance mechanism in variable-precision inference. [Chen et al.](https://arxiv.org/html/2610.38277v2) [Chatelain and de Oliveira Castro](https://arxiv.org/html/2610.01889v2)

The independent finite checks use exact rational phase lengths and probabilities when $e^h$ is an integer. They read no model, corpus or experiment output. [Arithmetic checks](../tests/theory_check.py)
