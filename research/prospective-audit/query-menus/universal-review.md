# Independent review of the multiple-file minimax bounds

Both proposed constants are valid and jointly attainable. The claim concerns one fixed menu of \(m\) files in one observation cell. It bounds excess forward KL when the reader chooses one of those files, with randomization interpreted as the expectation of the chosen file's loss. An arithmetic mixture of the candidate distributions under a new log loss defines a different action. I was given the proposed constants, proof ideas and example, then derived the bounds from the payoff matrix and checked the example independently. I contributed the effective-dimension refinement below.

## Upper bounds

Let \(x_i(p)=L_i(p)-L_m(p)\) and \(x_m(p)=0\). Put
\[
 \Delta=\sup_{p,p'}\max_{i,j}
     \left|(x_i-x_j)(p)-(x_i-x_j)(p')\right|.
\]
For finite-alphabet teachers and positive candidates, \(L_i-L_j=\langle p,\log(q_j/q_i)\rangle\). Thus \(\Delta\le BD\), where \(D\) is the TV diameter and \(B\) bounds every pairwise log-ratio oscillation. The argument below works for arbitrary finite loss vectors with finite \(\Delta\).

For deterministic choice put \(c_{ij}=\sup_p(x_i(p)-x_j(p))\). The exact minimax regret is \(R_{\rm det}=\min_i\max_j c_{ij}\). Choose a worst successor \(j\) at each \(i\). If \(R_{\rm det}>0\) these choices contain a directed cycle of length \(2\le k\le m\). For one edge choose a teacher within \(\varepsilon\) of its supremum. At that same teacher each of the other \(k-1\) edge differences is within \(\Delta\) of its own supremum. Summing the edge differences gives zero and hence
\[
 kR_{\rm det}\le\sum_{\rm cycle} c_{ij}\le(k-1)\Delta+\varepsilon .
\]
Letting \(\varepsilon\downarrow0\) proves \(R_{\rm det}\le(1-1/m)\Delta\).

For a finitely supported teacher prior take independent \(X,Y\) with that prior and choose a minimizing index \(a(X)\) by a fixed tie rule. A reader which draws its action with the marginal law of \(a(Y)\) has Bayes regret
\[
 \frac12\,\mathbb E\left[(x_{a(Y)}-x_{a(X)})(X)
                           -(x_{a(Y)}-x_{a(X)})(Y)\right]
 \le\frac{\Delta}{2}\Pr[a(X)\ne a(Y)] .
\]
The collision probability is \(\sum_i\Pr[a(X)=i]^2\ge1/m\). For any finite teacher subset, finite-game minimax now gives one mixed action whose worst regret on the subset is at most \((1-1/m)\Delta/2\). Each teacher's acceptable mixed actions form a closed set in the compact probability simplex. The finite-intersection property gives one action for the entire cell. This step permits nonclosed teacher sets, unattained worst cases and arbitrary ties. It does not require a least-favourable probability measure on an infinite cell.

## Effective dimension and a geometric antecedent

Let \(d\) be the affine dimension of the vectors \(x(p)\). The same reasoning yields
\[
 R_{\rm det}\le\frac{d}{d+1}\Delta,\qquad
 R_{\rm mix}\le\frac{d}{2(d+1)}\Delta.
\]
At \(d=0\) a single minimizing action works for every teacher. On the affine hull of \(x\) use the norm \(\|z\|=\max_i z_i-\min_i z_i\) on differences with \(z_m=0\). Its diameter is \(\Delta\). For any \(s\le d+1\) score vectors their centroid is within \((1-1/s)\Delta\) of all \(s\) vectors. By Helly's theorem, the closed balls of radius \(d\Delta/(d+1)\) centered at all the score vectors have a common point \(z\) in this affine hull; finite dimensional compactness applies if the set is infinite. Choose a minimizing coordinate \(i\) of \(z\). For any competitor \(j\), \(x_i-x_j\le (x_i-z_i)-(x_j-z_j)\le\|x-z\|\). This recovers the deterministic bound as a consequence of the classical Bohnenblust circumradius bound in a normed space. [Bohnenblust, *Convex Regions and Projections in Minkowski Spaces* (1938), Theorem 6](https://www.jstor.org/stable/1968786) · [Jahn, Martini and Richter, equation (1)](https://msp.org/pjm/2017/289-2/pjm-v289-n2-p02-p.pdf)

For the mixed bound, on any finite teacher subset the optimal Bayes regret under prior \(\lambda\) is
\[
 \min_i\mathbb E_\lambda x_i-\mathbb E_\lambda \min_i x_i .
\]
Keep the mean score vector fixed and minimize the second term over priors on the same finite subset. In affine coordinates the linear program has at most \(d+1\) independent equality constraints including unit mass. An optimal extreme point has at most \(d+1\) positive probabilities, and its Bayes regret is at least as large as the original one. The collision probability at this prior is at least \(1/(d+1)\), even if different support points select different actions. Applying minimax and compactness as above gives the stated improvement. This derivation uses finite-dimensional linear programming and the exchange of two independent draws. The finite search for antecedents established the deterministic geometric connection; priority for the mixed-action constant remains open.

## Sharpness, fixed catalogues and boundary cases

For \(m\ge2\) use \(m\) vocabulary symbols indexed by \(0,\ldots,m-1\). Define
\[
 h_j(t)=\frac{B}{m}((j-t)\bmod m),\qquad
 q_j(t)=\frac{\exp(-h_j(t))}{\sum_u\exp(-h_j(u))},\qquad
 p_t=(1-D)\mathbf u+D\delta_t,
\]
where \(\mathbf u\) is uniform and \(0\le D\le1\). All columns have the same normalizer and the same uniform mean. For indices separated by \(a\in\{1,\dots,m-1\}\), their cost difference takes the two values \(aB/m\) and \((a-m)B/m\), up to sign. Its oscillation is \(B\). Any two distinct teachers are at TV distance \(D\). Therefore the regret matrix is
\[
 L_j(p_t)-\min_i L_i(p_t)=D h_j(t).
\]
Every column has maximum \((1-1/m)BD\). Every row and every column has mean \((1-1/m)BD/2\). Uniform choice over candidate files gives the mixed upper value, and the uniform teacher prior gives the matching lower value. These equalities use the normalized positive candidates themselves. The score vectors have affine dimension \(m-1\) when \(BD>0\): consecutive differences of rows, before quotienting by constants, are a common constant vector plus a nonzero coordinate vector, and these coordinate directions span the quotient.

With just two teachers, choose a best candidate at each. Let \(a,b\ge0\) be the regrets at each teacher of using the other's best candidate. Then \(a+b\le\Delta\). Choosing one of these two actions gives worst regret at most \(\min(a,b)\le\Delta/2\); mixing them gives at most \(ab/(a+b)\le\Delta/4\), with zero regret when \(a+b=0\). Other available files may improve both values. If \(m>2\) and \(BD>0\), keep the cyclic candidate library fixed and retain any two of its teacher rows. They have the same TV diameter \(D\) as the full family yet both minimax values are strictly smaller. This proves that diameter alone cannot specify the answer for a fixed catalogue. It does not assert that every two-teacher subfamily attains the two-action bounds.

The cyclic finite-alphabet construction permits zero teacher probabilities at \(D=1\). Under a strictly positive, finite FP32 softmax teacher restriction, exact TV distance one between two rows is unavailable. The \(D\uparrow1\) continuous construction establishes a limiting statement for unrestricted positive real logits; the finite FP32 grid and a purchased physical prefix impose extra realizability requirements. The construction uses at least \(m\) symbols for its full effective dimension. If the alphabet is smaller, the dimension bound can be sharper. For \(m=1\), \(B=0\) or \(D=0\) the regret vanishes. On an infinite vocabulary one needs well-defined finite losses or explicitly defined finite pairwise contrasts. For panel averages the proof applies directly to the normalized mean score vectors; a bound \(BD\) follows, for example, from uniform row-wise \(B\) and the supremum of the mean row TV distances.

As a numerical cross-check, I verified the cyclic row maxima and both uniform averages with rational arithmetic at every \(m=2,\ldots,12\). On 36 finite integer loss tables with 2–4 actions and 2–5 teachers I independently enumerated the vertices of the mixed-action regret linear program using fractions and checked both effective-dimension inequalities. These calculations supplement the proofs and give no extra physical witnesses for the Qwen cache.
