# Paired forward-KL certificates for the matched qeval records

For each document, the reader opens the original 44-byte envelope and the recorded $K$ token IDs (int64), $K$ stored log probabilities (binary32), and one binary32 residual per row. The standalone representation costs $44+n(12K+4)$ bytes for $n$ positions. Smol uses $K=2048,4096$ and Qwen uses $K=6331,12661$ at the two original ceilings. The decoder verifies the file digest, length and document binding from the locked manifest. All candidate logits are on the registered vocabulary.

The original writer applies the CPU binary32 last-dimension log-softmax to the FP32 teacher and calls the pinned qeval `topk_of`. After selecting the head, qeval exponentiates the *stored* log probabilities in binary64, sums them, subtracts from 1, clamps the result at zero, and converts to FP32. The transmitted residual is thus computed from values already in the record. The actual omitted probability is $1-\sum_{i\in H}p_i$ and varies jointly with the possible true head probabilities. Using the transmitted residual as its exact value would give an invalid feasible set.

## Information supplied to each reader

| Reader | Teacher information | Guarantee |
|---|---|---|
| Physical, common offset (`offset`) | The original bytes | Outer bound for the pinned last-dimension kernel under its ordered FP32 subtractions. No accuracy hypothesis on its shared transcendental normalizer. |
| Physical, bounded normalizer (`avx2`) | The same bytes | A tighter outer bound under the additional AVX2 elementary-function and sum contract below. |
| Ideal top-$K$ (`ideal`) | Exact top-$K$ probabilities and IDs, exact remaining mass, and rank cap in the mathematical observation | A numerical outer enclosure of the extremum for that observation. It uses the dense teacher once to construct the oracle. |

The physical sets can include distributions that would produce different bytes. Failure to certify with either outer bound supplies no impossibility result for an arbitrary physical decoder. The earlier [sparse identification study](../../../sparse-identification/README.md) constructed alternatives by explicitly re-encoding them through the pinned writer at $K=128$. Exact collisions give lower bounds for those observations and candidate panels. They do not calculate the upper bounds for the matched widths used here. The ideal observation isolates uncertainty from the unreported tail while allowing arbitrary teacher distributions consistent with its top-$K$ data; a requirement that a distribution be produced by a specific trained model is additional information.

## Inverting the physical head

Write $M=\max_i z_i$, $a_i=z_i-M$, $w_i=\exp(a_i)$ and $S=\sum_i w_i$. Thus $0<w_i\le1$, $1\le S\le V$, and $p_i=w_i/S$. The pinned kernel computes a single finite binary32 number $c$ per row and writes

\[
y_i=\operatorname{fl}_{32}(\operatorname{fl}_{32}(z_i-M)-c).
\]

Both subtractions are monotone in $z_i$, and at a true maximum the result is $-c$. Hence $c=-\max_{i\in H}y_i$ is available even if top-$K$ breaks a rounded tie by selecting a different index. For $u=2^{-24}$, inverse rounding at a finite binary32 result $s$ introduces an absolute error at most $2u(|s|+1)$. Applying this twice gives the conservative enclosure

\[
 a_i \in [y_i+c-e_i,\,y_i+c+e_i],\qquad
 e_i=16u(|y_i|+|c|+1).
\]

Indeed each final-subtraction preimage lies in an interval of radius $2u(|y_i|+1)$ around $y_i$; adding $c$ gives the corresponding interval for the rounded first subtraction, whose preimage enlarges each endpoint by at most $2u(|y_i|+|c|+2u(|y_i|+1)+1)$. The displayed factor covers both allowances and the binary64 endpoint calculations. Inverting the *upper* edge at the least retained $y_i$ also bounds every omitted $a_j$ by monotonicity, including ties. Intersect with $a_i\le0$ and exponentiate outwards. This yields separate head intervals $l_i\le w_i\le h_i$, with all omitted coordinates in $[0,h_K]$. In particular the same $S$ divides all head and tail entries, and the normalized tail mass plus the normalized head mass is always one. The common-offset reader intersects $[1,V]$ with the outward sum of these weight boxes.

## Optional AVX2 normalizer enclosure

The installed Windows CPU wheel is Torch 2.6.0+cpu at Git `2236df1770800ffea5697b11b0bb0d910b2e59e1`. Its advertised CPU capability on the capture host is AVX2. The FP32 last-dimension route first computes $M$, then lane-wise exponentials of the rounded shifts, adds the vectors, reduces the lanes, and finally applies one vector logarithm. The vector width is eight binary32 entries. The installed `functional_base.h` implements `map_reduce_all` by one running accumulator per lane and a horizontal reduction. The installed AVX2 vector header calls `Sleef_expf8_u10` and `Sleef_logf8_u10`. Hashes and links below identify this source and binary contract. Each logarithm or exponential on the normal range is assumed to be within one binary32 ulp of the mathematical value. For arguments below $-63$, require nonnegative exponential outputs bounded by $\exp(-63)(1+4u)+2^{-120}$. These are explicit numerical-kernel assumptions; a build using different arithmetic needs its own check. [PyTorch FP32 kernel](https://github.com/pytorch/pytorch/blob/2236df1770800ffea5697b11b0bb0d910b2e59e1/aten/src/ATen/native/cpu/SoftMaxKernel.cpp#L28-L104) · [AVX2 wrappers](https://github.com/pytorch/pytorch/blob/2236df1770800ffea5697b11b0bb0d910b2e59e1/aten/src/ATen/cpu/vec/vec256/vec256_float.h) · [vector reduction](https://github.com/pytorch/pytorch/blob/2236df1770800ffea5697b11b0bb0d910b2e59e1/aten/src/ATen/cpu/vec/functional_base.h) · [SLEEF conventions and project](https://github.com/shibatch/sleef)

For $a_i\ge-64$, the argument rounding changes its exponent by at most $65u$ in log scale. One ulp of a normal positive exponential is at most $2u$ times its magnitude. For $a_i<-64$, both exact and computed contributions are bounded by $\exp(-63)(1+4u)+2^{-120}$. Even $151936$ such terms sum to less than $10^{-20}$, while $S\ge1$. Each nonnegative summand traverses at most $D=\lceil V/8\rceil+16$ binary32 additions, as both registered vocabularies are multiples of eight. A rounded normal addition changes the log of the sum by at most $u/(1-u)$ per level. Any subnormal loss is covered by a further $V D\,2^{-126}<10^{-27}$ in absolute mass. The resulting log argument lies between $1/2$ and $2V$ so its logarithm has magnitude below 13. The logarithm's one-ulp allowance contributes at most $26u$. Combining these bounds with outward endpoint rounding gives

\[
  |\log S-c|\ \le\ (D+160)\frac{u}{1-u}.
\]

This deterministic margin is fixed by vocabulary width, independently of scores or observed coverage. Intersect the previous bounds on $S$ with the outward exponential of $[c-\epsilon,c+\epsilon]$. The new admissible region requires the same bounded denominator for every coordinate and the same maximum hidden tail weight.

## Extremizing the ranking contrast

For candidate logits $A,B$ the row difference in forward KL is $\log Z_A-\log Z_B+\sum_i p_i d_i$, where $d_i=B_i-A_i$. The existing certified candidate log-partition enclosures and the subtraction allowance are included in the interval. For $S_-\le\sum_i w_i\le S_+$ and $l_i\le w_i\le h_i$, the support to compute is

\[
\sup_w \frac{\sum_i w_i d_i}{\sum_i w_i}.
\]

At a fixed denominator $s$, begin with $w=l$ and distribute $s-\sum l_i$ in descending $d_i$ order up to each capacity $h_i-l_i$. An exchange of two units of adjustable mass from a smaller to a larger coefficient cannot decrease the numerator. As $s$ increases the numerator is piecewise linear with nonincreasing slopes. Its ratio to $s$ is first increasing and then decreasing (allowing a constant segment). Thus the best unconstrained ratio occurs at a prefix endpoint; if that mass lies outside $[S_-,S_+]$, use the adjacent permitted boundary. The ideal case has $s=1$ and exact head entries. This reduces to assigning the exact omitted mass in decreasing contrast order subject to the smallest retained probability as a per-coordinate cap.

Numerical sorting and cumulative sums only propose a multiplier $\mu$. For every $\mu$, set $A(\mu)=\sum_i(h_i\ \text{if }d_i\ge\mu\text{ else }l_i)(d_i-\mu)$. Then
\[
\frac{\sum_i w_i d_i}{\sum_i w_i}
\ \le\ \mu+
\begin{cases}
 A(\mu)/S_-, & A(\mu)\ge0,\\
 A(\mu)/S_+, & A(\mu)<0 .
\end{cases}
\]
For an interior optimum, choose $\mu$ at the attained ratio, where the unnormalized residual vanishes. At a bounding mass use the marginal coordinate's contrast. These choices attain the analytical support of the closed rank-cap relaxation in exact arithmetic. Under a deterministic top-K tie rule an extremum on a boundary can be only a supremum or infimum for the original observation. The resulting outer certificate still applies. The implementation gives a valid upper bound for *any* multiplier selected, including rounded candidates near ties. Applying it to $-d$ gives the lower bound. Sorting each candidate-pair contrast once supports all widths and observation types.

The final residual is recomputed by balanced binary64 summation, with at most 24 addition levels because $V\le2^{24}$. For $T=\max(1,|\mu|,\max |d_i|)$, the errors from rounded subtraction, multiplication, and this sum are less than $2^{-40}T\sum h_i$: even $32$ unit roundoffs per path times $2T$ is below this allowance. An outward upper bound for $\sum h_i$ is used. The total-weight endpoints have a $2^{-43}$ relative allowance; subsequent division, offsets and returned endpoints round outwards. The repository's verified exponential supplies an additional $2^{-44}$ relative margin on $[-64,64]$; values below $-64$ get lower endpoint zero and upper endpoint at $-64$. The oracle's head uses the existing certified dense softmax error and an extra $2^{-700}$ absolute allowance for shifts below $-512$.

## Recheck

The host query `print(torch.__version__, torch.version.git_version, torch.backends.cpu.get_cpu_capability())` returned `2.6.0+cpu 2236df1770800ffea5697b11b0bb0d910b2e59e1 AVX2`. The build reports MSVC 192930157, `PERF_WITH_AVX=1`, `PERF_WITH_AVX2=1`, and `USE_OPENMP=ON`. The original qeval loader sets Torch to one thread. Its input is a contiguous CPU float tensor with ordinary strided layout and no dtype conversion. [ATen CPU dispatch](https://github.com/pytorch/pytorch/blob/2236df1770800ffea5697b11b0bb0d910b2e59e1/aten/src/ATen/native/SoftMax.cpp)

Run `python -B check_bounds.py` in this directory to compare the implementation with exact rational enumeration of all box/sum vertices in small examples, including fixed and variable mass. Running `../../../../../../qeval-env/Scripts/python.exe -B check_bounds.py --torch` also exercises the actual pinned qeval writer on synthetic rows of both registered vocabulary sizes. Neither command evaluates a study menu.

| Component | SHA-256 |
|---|---|
| `qeval-source.py` | `00896ec22cc74f90974b049dfd50fd69ccd371ed8c0833472cfe5232b9438f01` |
| `torch_cpu.dll` | `a3c7f13b2ff03c049487facd12e87df2f915db09d22c935eb85a4ae3d6119bcd` |
| `functional_base.h` | `73b0c235bb198bf153462bd3aeb49b052696687b01f5ec58cb4d205a9564a5e5` |
| `vec256_float.h` | `852167f9ae628a7c00b03215345dd033c127c8b8a3fa3708fe229b44e4704c96` |


The publisher QA panel adds LFM350 with V=65,536, also divisible by eight; the same lane-depth calculation gives a conditional normalizer radius 0.0004987716973. The registered guard covers 49,152, 65,536 and 151,936. The extension uses the pinned runtime assumptions above.
