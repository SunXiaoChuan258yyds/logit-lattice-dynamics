# Certification under a public menu distribution

Use the three-state, single-row KL construction with $G\ge2$ disjoint classes, no advice, and adjacent loss gap $\Delta>2\gamma$. The public law $\pi$ draws one member per class independently of the teacher and reader coins. Allow at most $B$ exact individual KL queries before the draw. A released action must have expected regret at most $\gamma$ for every teacher consistent with its realized query transcript. Its optimal worst-teacher coverage is
$$
V_\pi(B)=\max_{|S|\le B}\pi(A_S),\qquad A_S=\{M:M\subseteq S\}.
$$
On the all-middle teacher fix the preprocessing coins and let $S$ be the queried candidates. For an unqueried $i\in M$, changing only its state to high or low preserves the adaptive transcript. An action putting probability $a$ on $i$ incurs respectively $(1-a)\Delta$ or $a\Delta$. Thus even randomized actions cannot certify this menu. Averaging over the coins preserves the upper bound. Querying a maximizing fixed $S$ and releasing a minimum-loss member of every contained menu attains it.

**Correlated demand.** Take $\pi$ uniform on the $m>0$ edges of an explicitly listed bipartite graph and set $B=2k$. Selecting $x,y$ vertices on the two sides covers at most $xy\le k^2$ edges. Equality requires $x=y=k$ and every cross-edge present. Hence $V_\pi(2k)\ge k^2/m$ exactly when a $K_{k,k}$ exists. When $k$ is part of the input this threshold decision is NP-complete by Balanced Complete Bipartite Subgraph and direct edge counting. Instances with $m<k^2$ are immediate no instances. The reduction distinguishes adjacent integer edge counts. [Johnson, 1987](https://doi.org/10.1016/0196-6774(87)90021-6)

**Independent demand.** For a product law $\mu$, sort the probabilities $w_{g,j}$ in each class in descending order. For class counts $k_g$, selecting the leading entries maximizes coverage at $\prod_g F_g(k_g)$, where $F_g(k)=\sum_{j=1}^k w_{g,j}$. If $B<G$ coverage is zero. Otherwise start with one entry per class and repeatedly take the largest available ratio $w_{g,k_g+1}/F_g(k_g)$, up to budget or exhaustion. Each class's ratios decrease weakly, so this merges the feasible sequences of log gains $\ln(1+w_{g,k+1}/F_g(k))$ in descending order and maximizes the product. [Fox, 1966](https://doi.org/10.1287/mnsc.13.3.210)

If $\sup_A|\pi(A)-\mu(A)|\le\varepsilon$ and $S_\mu$ is product-optimal, then
$$
V_\pi(B)\le V_\mu(B)+\varepsilon
=\mu(A_{S_\mu})+\varepsilon\le\pi(A_{S_\mu})+2\varepsilon .
$$
