# A catalogue that exposes a fixed fraction of future-pair regret

Fix \(B>0\), tail mass \(0<M\le1\), cap \(c>0\), and an integer \(s\ge1\) with \(2s\le k\). Select \(2s\) tail tokens in \(s\) ordered pairs. Suppose \(M/s\le c\). On pair \(j\), the teacher \(p_\sigma\) puts mass \(M/s\) on the token with sign \(\sigma_j\in\{-1,1\}\), and zero on its partner. All other tail tokens have zero weight. The two possible teachers \(p_\sigma,p_{-\sigma}\) therefore have disjoint tails. An unrestricted future pair can induce deterministic excess \(BM/2\) and randomized excess \(BM/4\) on this two-teacher cell.

Choose one catalogue \(Q\) whose every pair satisfies \(\operatorname{osc}\log(q_a/q_b)\le B\). After the teacher cell is specified, the query may select any two catalogue entries. For \(0<\rho\le1\), let \(N_s(\rho)\) be the least number of entries sufficient for every cell to have some query inducing at least fraction \(\rho\) of its unrestricted excess. The least number may depend on whether the reader randomizes. Both obey the same bounds and exponent below. For \(0<\rho<1\),
\[
 \lim_{s\to\infty}\frac{\log_2 N_s(\rho)}s
     =1-H_2\!\left(\frac{1-\rho}{2}\right),
 \qquad N_s(1)=2^s.
\]
Here \(H_2(t)=-t\log_2t-(1-t)\log_2(1-t)\). The formula is for this explicit complementary-pair family. It gives a necessary condition for any catalogue that must cover every disjoint capped pair. Its construction suffices for the displayed family. Fixed \(M,c>0\) are admissible for all sufficiently large \(s\).

For each file let \(t_{aj}=\log(q_a(j,+)/q_a(j,-))\). The oscillation condition gives \(|t_{aj}-t_{bj}|\le B\) for all \(a,b,j\). Center each column at the midpoint of its catalogue range and multiply by \(2/B\), obtaining vectors \(w_a\in[-1,1]^s\). On the two teachers the signed loss gap for query \(a,b\) has absolute width
\[
 \frac{BM}{2s}\,|\sigma\cdot(w_a-w_b)|.
\]
Deterministic excess is at most one half of this width, and randomized excess is at most one quarter. A query that reaches fraction \(\rho\) thus needs \(\max_a|\sigma\cdot w_a|\ge \rho s\). For independent uniform signs, \(\mathbf E e^{u\sigma\cdot w_a}=\prod_j\cosh(uw_{aj})\le(\cosh u)^s\) for \(u>0\). Minimizing \(e^{-u\rho s}(\cosh u)^s\) at \(u=\tfrac12\ln[(1+\rho)/(1-\rho)]\) gives \(2^{-s[1-H_2((1-\rho)/2)]}\). The union bound over both signs and all files yields
\[
 N_s(\rho)\ \ge\ \tfrac12\,2^{s[1-H_2((1-\rho)/2)]}.
\]
Centering across the catalogue allows counting files individually. Counting query pairs here would lose a factor of two in the exponent. When \(\rho=1\), projection range \(2s\) requires attaining both \(+s\) and \(-s\) in each direction \(\sigma\). A cube point attaining \(+s\) is exactly \(\sigma\), so all \(2^s\) sign vectors must occur.

For the converse, put \(R=\lfloor s(1-\rho)/2\rfloor\) and \(V_R=\sum_{j=0}^R\binom{s}{j}\). Sample \(n=\lceil(s\ln2+1)2^s/V_R\rceil\) independent sign vectors. The expected number outside all their radius-\(R\) Hamming balls is at most \(2^s\exp(-nV_R/2^s)<1\). A covering \(C\) of size at most \(n\) therefore exists. Take a strictly positive base law assigning equal probabilities to the two tokens of each pair. For \(\tau\in C\cup(-C)\), multiply its two probabilities in pair \(j\) by \(\exp(B\tau_j/4)\) and \(\exp(-B\tau_j/4)\), respectively, leave other weights fixed, and normalize. All resulting laws have the same normalizer. Log-ratio oscillations across this entire catalogue are at most \(B\). For each \(\sigma\), choose \(\tau\in C\) within distance \(R\). Comparing \(q_\tau\) with \(q_{-\tau}\) gives the opposite gaps
\[
 \pm\frac{BM}{2s}\,\sigma\cdot\tau,\qquad
 \sigma\cdot\tau=s-2\,d_{\rm Ham}(\sigma,\tau)\ge \rho s.
\]
The deterministic and randomized excesses attain the required fraction. Hence \(N_s(\rho)\le 2n\), and the elementary binomial entropy estimate for \(V_R\) gives the limit. At \(\rho=1\) use all sign vectors directly. With strictly positive teachers, mixing each complementary pair with a common uniform tail of proportion \(\eta\) scales its TV diameter by \(1-\eta\). The constructed witness log-ratios have zero uniform-tail expectation, so its margins scale by the same factor. The lower-bound width scales identically. The conclusions for the fraction of the unrestricted two-teacher excess hold throughout this smoothed family with \(0\le\eta<1\).

The binary covering exponent and its randomized construction are classical. The part specific to this problem is the converse for *arbitrary positive real catalogue entries*, followed by a normalized softmax construction obeying the single global oscillation constraint and attaining the same exponent in a two-action decision. The formula gives no incidence estimate for real neural releases. [Potukuchi and Zhang, *Improved efficiency for covering codes matching the sphere-covering bound*](https://arxiv.org/abs/1902.07408) · [Dantsin et al., Lemma 4](https://aima.eecs.berkeley.edu/~russell/classes/cs289/f04/readings/Dantsin%2Bal%3A2002.pdf#page=5)

