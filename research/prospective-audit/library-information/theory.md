# What a known release directory reveals about a future comparison

A teacher row has a known head. Its unknown tail lies in \(P=\{x\in[0,c]^k:\sum_i x_i=M\}\), where \(c>0\), \(0<M\le kc\), and the head and tail together have mass one. The catalogue consists of fixed positive distributions \(q_0,\dots,q_{m-1}\). Every difference of forward KL losses is affine in \(x\). Relative to file 0, these differences are \(d\le m-1\) linear measurements of the tail, up to known constants. Measurements are fixed before the teacher is seen. We first grant their exact real values. This measures how far accurate evaluation of every released comparison transfers to a new file pair.

In fact any finite matrix of measurements can be realized this way. Extend each row \(a_j\) by zeros on the known head, choose \(q_0>0\), and put \(q_j(i)=q_0(i)e^{t a_{ji}}/\sum_lq_0(l)e^{t a_{jl}}\). Then \(L_0-L_j=t\,a_jx-\log\sum_lq_0(l)e^{t a_{jl}}\). A common \(t>0\) small enough meets any prescribed \(B>0\) for every catalogue pair and leaves all exact measurement fibers unchanged. This uses arbitrary positive distributions for the optimal design. An actual release catalogue supplies only its observed contrasts.

## Worst remaining diameter after all released losses are compared

For a \(d\)-row real matrix \(A\), the largest remaining total-variation diameter after observing \(Ax\) is
\[
 \Delta(A)=\max\{\tfrac12\|x-y\|_1:x,y\in P,\ Ax=Ay\}.
\]
For \(0\le d\le k-1\),
\[
 \inf_A\Delta(A)=D_d=\min\{M,kc-M,c\lfloor(k-d)/2\rfloor\}.
\]
The infimum is attained by measuring any \(d\) distinct coordinates. A reference softmax \(q_0>0\) and \(d\) single-coordinate tilts \(q_j(i)\propto q_0(i)\exp(\lambda {\bf1}_{i=j})\) realize these measurements through genuine KL differences for every \(\lambda>0\). Pairwise log-ratio oscillations in this catalogue are at most \(2\lambda\). The same lower bound holds if \(A\) has smaller rank.

To prove the formula, observe that \(v=x-y\) is a permitted difference exactly when
\[
 \sum_i v_i=0,\qquad |v_i|\le c,\qquad \tfrac12\|v\|_1\le\min(M,kc-M).
\]
Indeed, write \(x=v_++w,\ y=v_-+w\). One can fill \(0\le w_i\le c-|v_i|\) to mass \(M-\|v\|_1/2\) exactly under these conditions. At a vertex of \(\{v\in[-c,c]^k:Av=0,\sum v_i=0\}\), at most \(d+1\) coordinates are strictly inside the box. Otherwise a nonzero feasible direction supported on them preserves all equalities in both directions. Among the at least \(k-d-1\) saturated coordinates, at least \(\lceil(k-d-1)/2\rceil\) have the same sign. The positive and negative parts have equal mass, so their mass is at least \(c\lfloor(k-d)/2\rfloor\). Scaling along the ray imposes the remaining two bounds. Conversely, in the kernel of the coordinate reader at most \(k-d\) coordinates can be nonzero. One of the two signs then occurs on at most \(\lfloor(k-d)/2\rfloor\) coordinates. This proves the claimed optimum, including the zero-dimensional fiber. If \(M<kc\), mixing both tails with a common, arbitrarily small proportion of the uniform tail preserves equality of the readings and gives strictly positive tails below \(c\). For finite real logits the formula gives suprema.

By the original paper's Theorem 2, for arbitrary subsequent positive softmax pairs with log-ratio oscillation at most \(B\), the corresponding optimal worst excesses are \(BD_d/2\) for deterministic choice and \(BD_d/4\) for randomized choice. This is one row and a supremum over exact catalogue readouts and future pairs. One real measurement has arbitrary precision. The threshold concerns linear information and cannot be converted into a bit lower bound by multiplying by a floating-point word size. The result does not grant entropy-bearing absolute KL scores. All pairwise *differences* constitute the observation. [Original cell-regret theorem](../native/universal_tail/theorem.tex)

## Minimum catalogue that can witness every disjoint pair

Assume \(r=\lceil M/c\rceil,\ 2r\le k\). Consider two teachers with identical heads whose tails have disjoint supports, so their TV distance is \(M\). Ask for one fixed catalogue such that, for every such pair of teachers, two of its files are ranked in strictly opposite orders with a uniform positive margin. The least catalogue size is \(k-2r+2\).

For \(m\le k-2r+1\) the dimension formula gives \(D_{m-1}=M\). Compactness then gives two disjoint tails with exactly the same loss differences for every file in the catalogue. For the upper bound set \(s=k-2r+1\) and monitor \(s\) tail coordinates. Each of the largest \(r\) coordinates of any tail has mass at least
\[
 \delta=\frac{M-(r-1)c}{k-r+1}>0.
\]
The two disjoint sets of \(r\) indices cannot both lie among the \(2r-1\) unmonitored coordinates. For a monitored coordinate \(j\) in one such set the two teachers therefore put at least \(\delta\) and exactly zero on \(j\). Choose \(\lambda=B/2\) and give each monitored coordinate reference probability \((e^{\lambda\delta/2}-1)/(e^\lambda-1)\). This is positive and at most \(\delta/2\) by convexity. As \(\delta\le M/k\), the remaining coordinates can share the leftover mass strictly positively. With the \(s\) single-coordinate tilts above, \(\log(q_j/q_0)=\lambda({\bf1}_{i=j}-\delta/2)\). The two teachers rank \(q_0,q_j\) oppositely with gaps of magnitude at least \(B\delta/4\). A common deterministic decision has worst excess at least \(B\delta/4\), a randomized one at least \(B\delta/8\). The guaranteed magnitude can be small. The construction establishes the first strictly detectable separation, with no claim of a useful fixed margin at this catalogue size.

In the positive interior exact disjointness is impossible. The equality and impossibility persist along arbitrarily small common smoothings on the lower-bound side. On the upper-bound side the strict margin persists in neighborhoods of the disjoint pairs. The catalogue may be designed for the known head, tail domain and row. The separate earlier Kneser threshold counts cache messages for arbitrary future pairs. Its numerical coincidence with this file count does not identify the two encoding problems.

## What remains unknown at the actual measured score vector

Fix the measured tail \(p\in P\), and grant its exact catalogue score differences. For \(s=\min(d+1,k)\), let \(C_p=\{x\in P:Ax=Ap\}\). Denote decreasing rearrangements by subscripts in parentheses. Then \(\max_{x\in C_p}\mathrm{TV}(p,x)\) is at least the greater of
\[
 \sum_{j>\lceil M/c\rceil+d}p_{(j)},\qquad
 M-\sum_i\frac{p_i^2}{c}-\sum_{j=1}^{s}\big[p_i(1-p_i/c)\big]_{(j)}.
\]
The second penalty is at most \(sc/4\). The sums may be empty. A vertex of \(C_p\) has at most \(s\) fractional coordinates. If it has any, at most \(\lceil M/c\rceil-1\) coordinates are equal to \(c\). Its support has size at most \(\lceil M/c\rceil+d\), which gives the first bound. For the second, express \(p\) as the mean of a random vertex \(Z\) of this compact polytope. On \([0,c]\) the function \(\min(p_i,t)-p_it/c\) vanishes at both ends and has maximum \(p_i(1-p_i/c)\). Only \(s\) terms can be positive for one vertex. Taking expectations bounds the mean overlap \(\sum_i\min(p_i,Z_i)\) from above. Subtracting from \(M\) proves the second bound. Smoothing a witnessing vertex toward \(p\) preserves the readout and gives a positive tail arbitrarily close to the bound when \(p>0\). For an actual top-512 observation, this smoothing also makes newly promoted entries strictly smaller than the cutoff on coordinates originally below the cutoff. Ties already at the cutoff keep their original priority. These completions are probability laws producible by finite *real* logits, and the theorem does not promise FP32 or checkpoint-realizable alternatives with exactly matching catalogue scores.

## A future query selected within the fixed catalogue

Within an observed cell \(C\), for a queried pair \(i,j\) put \(g(p)=L_i(p)-L_j(p)\), \(u=\max(0,\sup_C g)\), \(v=\max(0,-\inf_C g)\). Regret is \(\min(u,v)\) deterministically and \(uv/(u+v)\) in expectation with reader randomization, with value zero when \(u+v=0\). For randomized choice the reader picks \(i\) with probability \(v/(u+v)\). The worst catalogue query is the maximum over allowed pairs. The same algebra holds for a fixed panel's mean losses. The encoder may depend on the known catalogue and public cell but precedes the queried pair.

At tolerance \(\gamma\), join two compatible teachers if some allowed query exceeds \(\gamma\) on the optimal two-teacher decision. The test uses the opposite gaps \(a,b>0\) at the two teachers. The condition is \(\min(a,b)>\gamma\) or \(ab>\gamma(a+b)\), respectively. A set shares a message exactly when it has no edge. Indeed an excessive two-sided supremum for one query can be witnessed by one teacher near each extreme, since the inequalities are strict. Conversely each two-teacher obstruction applies to the whole class. A deterministic encoder's least message alphabet is consequently the chromatic number. This remains true for an infinite teacher set because there are finitely many catalogue orders, each itself a feasible color class. Free shared randomization at the encoder is a different experiment. At zero tolerance with no ties, the least alphabet equals the number of distinct order patterns on the allowed queries. With all pairs queryable these patterns are the realized strict total orders. At positive tolerance a common decision per pair need not come from one transitive order. Counting patterns of realized orders gives a constructive upper bound; a pairwise-incompatible witness set gives a lower bound. These are properties of zero-error function computation with bounded distortion and binary minimax regret. The substantive calculations above evaluate the affine measurements themselves and condition them on the observed physical cache.

