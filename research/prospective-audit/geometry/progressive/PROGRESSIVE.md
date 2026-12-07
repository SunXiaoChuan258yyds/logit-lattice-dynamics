# The cost of revealing different precisions for different documents

## English abstract

How many bytes must a verifier buy to certify one fixed quantized candidate against every rival? For $N$ documents with the same positive prices $a_j$ per successive stage, the sharp general worst-case expected ratio to the smallest sufficient prefix cost in hindsight is $1+(N-1)\max_r D_r^2/(D_r^2+\sum_{j\le r}a_j^2)$, where $D_r$ is the cumulative price. A randomized partition into consecutive stages attains the bound. At 24 documents and 4, 6, 8, 12 and 16 bits, the factor is **19** and is sharp for actual b13032 encoding. Five seven-token teacher rows share their initial code prefixes and both binary32 headers. Each alternative first reveals a decisive distinction at a different precision. The result concerns adversarial finite logits and incremental bit-plane transfers under the specified information interface. Savings on model checkpoints require separate measurement.

## 中文摘要

固定一个候选，证明其相对全部对手的平均 KL 超额均不超过容差。若 $N$ 篇文档各阶段的补读价格均为 $a_j>0$，记 $D_r=\sum_{j\le r}a_j$。以完整数据揭开后所需的最小证书成本为基准，一般逐层观测模型的最佳随机核验策略具有精确的最坏期望成本比 $1+(N-1)\max_r D_r^2/(D_r^2+\sum_{j\le r}a_j^2)$。按随机分块次序补读即可达到上界。24 篇文档采用 4、6、8、12、16 位菜单时，成本比为 **19**，且在 b13032 写入器上达到下界。构造的五种七词表教师输出具有相同的高 4 位和两个单精度行头，四种替代输出分别在四个不同精度首次提供决定性信息。该结论适用于指定信息接口下的最坏情形。在真实模型库上的字节节省仍需单独测量。

## Information and cost

Start after the same headers and first four bits have been fetched for all documents. A stage purchases the next retained bit planes for **all positions of one document** and checks the certificate. Fix a library, document lengths, a provisional candidate and a valid implementation of the multi-rival certificate. If more prefix bits arrive, intersect the new physical intervals with the old ones. This makes every previously valid certificate persist. Rectangular independent row uncertainty permits adding per-row rival upper endpoints. With shared-parameter constraints, any valid monotone joint check can replace that sum.

The comparison $C^*$ is the least *additional* cost of any vector of document depths for which this same check passes on this instance. A finite $C^*$ requires that the full menu certify the frozen recommendation. Initial certificates cost zero; when even full words fail, a zero-error procedure can return uncertified after exhausting the menu. Header bytes, the first pass, index overhead and any alignment must be charged identically. One plane costs $R\lceil V/8\rceil$ bytes for $R$ equally long rows of vocabulary $V$ packed separately per plane with no further per-action padding. A common multiplier cancels from the ratio. Reading the low bits of an untouched interleaved uint16 file generally fetches full words or storage pages. The progressive byte model requires an explicitly bit-sliced store or a server offering these responses. Candidate inference, re-encoding, seeking and page I/O have separate costs.

## Four registered precision increments

The initial observation contains the paid four-bit words, both binary32 row headers, document and candidate IDs fixed independently of the hidden scenario, public tokens and the scored candidate logits. Responses reveal just the purchased prefix bits and public fixed lengths. No full-file, dense-row, high-precision row or unbought-prefix content hash is visible to this reader. It receives no hidden-teacher identifier from which to look up the scenario, no future replies and no free rerun of the teacher. Public checksums in a reproducibility archive serve an independent replay purpose. If that archive is supplied to the online reader, a dictionary of the finitely many witness hashes can distinguish them for free and the information lower bound does not apply. This comparison fixes the incumbent, including when another candidate could already be certified.

In units of one plane the prices are $a=(2,2,4,4)$, with cumulative costs $D=(2,4,8,12)$. In a block of consecutive stages, visit documents in a uniform permutation and read that block for each document, checking after each purchased stage. Draw one of three partitions before observing outcomes.

| Probability | Blocks of successive additional costs |
| --- | --- |
| $2/23$ | $(2,2,4,4)$ |
| $3/23$ | $(2,2)$, then $(4,4)$ |
| $18/23$ | $(2)$, $(2)$, $(4)$, then $(4)$ |

Write $t_{ir}$ for the number of paid units at which document $i$'s stage $r$ would be reached if the order ran to exhaustion. If the block occupies cumulative depths $A$ through $B$, then
$$
 E t_{ir}=D_r+(N-1)(A+B)/2 .
$$
This follows by paying all $N A$ units of preceding blocks, an average of $(N-1)/2$ other documents in the present block, and $D_r-A$ within this document. The three midpoint vectors are $(6,6,6,6),(2,2,8,8),(1,3,6,10)$. Their mixture is $(18/23)D$.

For any sufficient vector $r_i$, all its nonzero terminal stages have been observed by time $\max_{i:r_i>0}t_{i,r_i}$, at which point monotonicity guarantees success. Bounding the maximum by the sum gives
$$
 E T\le [1+18(N-1)/23]C^*.
$$
This bound holds simultaneously for any number of rivals. It concerns the entire certificate predicate, so it also covers a joint check sharper than coordinatewise upper bounds.

For the matching lower bound in the **general** model, consider tables of initially invisible stage responses that are all zero except at one $(i,r)$. A certificate requires finding a one, and the best sufficient prefix costs exactly $D_r$. Follow a deterministic policy on its common all-zero path. The successive purchased jobs have lengths $a_r$ and completion times $t_{ir}$, so
$$
 \sum_{i,r}a_r t_{ir}
 =\tfrac12[(12N)^2+40N],\qquad
 \sum_{i,r}a_r D_r=\tfrac N2(12^2+40).
$$
The first identity counts every product of distinct job lengths once and every square once. Hiding the one at $(i,r)$ with probability proportional to $a_rD_r$ gives an average ratio $T/D_r$ of $1+18(N-1)/23$. Conditioning on the internal randomness gives the same lower bound for randomized policies. Common side observations reveal nothing on this subclass. The ratio limits guarantees based only on nested observations, even with just one rival. The response model alone gives this lower bound for arbitrary $N$. A native construction realizing all stages at $N=24$ is given below.

If each of $L$ stages costs one unit, take the all-single-stage partition with probability $L/(L+1)$, and the single full-depth block otherwise. The same midpoint calculation and weighted counting argument give the sharp general ratio $(NL+1)/(L+1)$. Different menus have different hindsight optima. At $L=1$ the answer reduces to the known equal-edge star search ratio $(N+1)/2$.

**Finite budgets.** Let a fixed sufficient vector require $k$ documents when only the next bit plane remains. Uniform sampling without replacement for a budget of $b$ documents contains this vector with probability $\binom bk/\binom Nk$, zero for $b<k$. The expected cost to contain it is $k(N+1)/(k+1)$; additional sufficient sets can stop the policy sooner. For a general menu and a recorded sufficient vector, the above random block rule permits an exact comparator at every budget. Discard completed blocks before the deepest required stage, because the policy finishes all of them. In the last required block $(A,B]$, let $S=\{i:D_{r_i}>A\}$, $k=|S|$ and let $w=B-A$. Budget $b<NA$ gives zero containment probability. For $b\ge NA$, write $b-NA=qw+s$, $0\le s<w$. If $q\ge N$, the probability is one. Otherwise it equals
$$
 \frac{\binom qk}{\binom Nk}
 +\frac{|\{i\in S:D_{r_i}-A\le s\}|}{N}
  \frac{\binom q{k-1}}{\binom{N-1}{k-1}} .
$$
Either every required document is among the first $q$ or the next document is the last required one and its cost fits in the remainder. Use the convention $\binom ab=0$ for $b>a$. Averaging over the three partitions gives a lower bound on actual success probability at $b$, since other sufficient vectors may also occur. These probabilities compare strategies on a fixed instance. They give no distribution on libraries.

## Arbitrary common stage prices

Let the $L$ prices $a_j>0$ be the same for every document. Put $D_r=\sum_{j\le r}a_j$, $S_r=\sum_{j\le r}a_j^2$ and
$$
 \lambda=\max_{1\le r\le L}\frac{D_r^2}{D_r^2+S_r}.
$$
The optimal worst-case expected cost ratio in the general nested model is $1+(N-1)\lambda$. The upper bound applies to every joint certificate that persists under refinement. The lower bound specializes to a hidden positive stage plus the all-negative input. Native realization for a particular menu is a separate requirement.

**Lower bound.** Fix $r$ and hide the witness among the first $r$ stages with probability proportional to $a_jD_j$. Omit deeper purchases when lower bounding the corresponding completion times. The counting identity already used above gives a ratio of at least $(ND_r^2+S_r)/(D_r^2+S_r)$. Maximizing over $r$ yields the claim. This is Lemma 1 of Angelopoulos, Dürr and Lidbetter applied to consecutive prefixes on identical paths. [Author manuscript](https://arxiv.org/pdf/1602.06258#page=11)

**Upper bound.** Set $y_j=D_j-a_j/2$ and consider the increasing vectors $x$ with
$$
 \sum_{j\le r}a_j(x_j-y_j)\ge0,\qquad
 \sum_{j\le L}a_j(x_j-y_j)=0.
$$
For a contiguous partition, the stage in a block $(A,B]$ has the block's weighted mean of $y$, namely $(A+B)/2$. Its expected completion time is $D_j+(N-1)(A+B)/2$.

The above polytope is exactly the convex hull of these block-average vectors. Block averages are increasing and meet all the prefix constraints because $y$ is strictly increasing. Conversely, at a tight proper prefix $r$ the adjacent prefix inequalities imply $x_r\le y_r<y_{r+1}\le x_{r+1}$. Between consecutive tight prefixes, if $x$ has two distinct constant runs, perturb their heights in opposite directions preserving their total weighted sum. Small perturbations of both signs remain feasible. Thus each vertex is constant between its successive tight prefixes, at the weighted mean on that interval. Such vectors are vertices since the identified tight prefixes and within-block equalities determine them uniquely. This is a finite weighted monotone-majorization argument. The interval-pooling description of extreme points has established precedents. [Kleiner, Moldovanu and Strack, 2021](https://www.econ.uni-bonn.de/micro/en/moldovanu/publications-1/extreme-points-final_combined.pdf/@@download/file/extreme-points-final_combined.pdf)

Choose $x_j=\min(\lambda D_j,t)$, where $t$ makes its weighted sum equal $\sum a_j y_j=D_L^2/2$. Such $t$ exists because $\sum_{j\le r}a_jD_j=(D_r^2+S_r)/2$. Before truncation the prefix inequalities follow from the definition of $\lambda$. After truncation their increments are $a_j(t-y_j)$, whose signs can change only from positive to negative. The cumulative slack remains nonnegative between the last untruncated prefix and the final zero. Thus $x$ is feasible and $x_j\le\lambda D_j$. Sample a partition with expected block midpoints $x$. Its expected arrival time for any fixed stage is at most $[1+(N-1)\lambda]D_j$. Summing over terminal stages of a least-cost joint certificate proves the bound.

For rational prices, [sample_blocks](policy.py) draws an optimal partition with exact rational arithmetic. It moves along the two-run perturbation until the first new equality in either direction and randomly selects a boundary point with probabilities that preserve the current conditional mean. Each move increases the rank of tight constraints and preserves all previously tight constraints. At most $L-1$ moves reach a vertex. The explicit three-way mixture for prices $(2,2,4,4)$ is a simpler implementation with the same guarantee. For instance, $(1,1,10)$ has maximizing prefix 2, so the obstruction can precede the end of the menu.

## Lower bounds for an actual stored instance

For a fixed revealed trace let $\mathcal U_j(r)$ be the mean physical upper excess against rival $j$. A cheap arithmetic lower bound on $C^*$, for the common case $\mathcal U_j(r)=\sum_i U_{ij}(r_i)$ with document weights incorporated, is obtained as follows. Choose nonnegative weights $\lambda_j$ and a price $\gamma>0$. Every sufficient vector satisfies
$$
 C^*\ge
 \frac{\sum_j\lambda_j[\mathcal U_j(0)-\tau]
 -\sum_i\max_{r\ge0}\{\sum_j\lambda_j[U_{ij}(0)-U_{ij}(r)]-\gamma D_r\}}{\gamma}.
$$
Indeed the weighted required reduction is a lower bound on the total reduction achieved by any certifying vector. Subtract $\gamma$ times its cost and upper bound the result by the sum of independent maxima. Rounding this lower bound upwards to an attainable cost and comparing to an explicit sufficient vector can certify a hindsight optimum. This is ordinary Lagrangian relaxation. Its value is independently verifiable, and it uses endpoints from the realized trace. A physical indistinguishability witness gives a lower bound even on a competing sound checker: if a compatible completion violates the tolerance at each still-unexcluded set of prefixes, no procedure can accept there.

## A common native row with a hidden witness at every registered stage

Use seven coordinates, $s=2^{-13}$, $t=61439$ and $\epsilon=1/256$. The original row consists of the following binary32 logits, in this order:
$$
 s(t+.5-\epsilon,\ 57344,\ 60416,\ 61184,\ 61424,\ 0,\ 65535).
$$
For alternative $r=1,2,3,4$ exchange the first logit with donor $r$ from the four interior coordinates. The writer's scale is $s$. The first code is 61439 and the four donor codes are their displayed integers. The initial 4-bit code prefixes of the five rows coincide. The highest code is unique and is on coordinate 7. All exponentials evaluated by the writer are binary32 values between $2^{-12}$ and 1. Their seven-term sum in binary64 is exact because scaling by $2^{35}$ gives integers whose sum is below $2^{38}$. Thus the swaps preserve both binary32 headers bit for bit, even for donors past the first two terms. All remaining code bits of an alternative agree with the original through stage $r-1$. The first token's possible maximum code after purchasing the distinguishing stage is as follows.

| Donor code | Bits still identical | First distinguishing bits | Largest possible first code then |
| --- | --- | --- | --- |
| 57344 | 4 | 6 | 58367 |
| 60416 | 6 | 8 | 60671 |
| 61184 | 8 | 12 | 61199 |
| 61424 | 12 | 16 | 61424 |

A quantitative certificate must also handle genuine teacher logits lying between quantizer levels. Let $b$ be the writer's clipped minimum and $x$ the largest true logit. In every row with this scale and these high prefixes, coordinate 7 is the unique maximum, by monotonicity of the scalar encoder. Set $H=t+.5+1/256$ and $L=65535-1/64$. Then $z_1-b\le Hs$ and $x-b\ge Ls$. To see the second inequality, put $D=\operatorname{fl}_{32}(x-b)$. The header $\operatorname{fl}_{32}(D/65535)=s$ gives $|D/s-65535|\le65535\,2^{-23}<1/128$, using a conservative one-ulp allowance for division. $D$ is just below 8, so subtraction adds at most $1/512$ scaled tick. Their sum is below $1/64$. For a positive interior code, multiplying $\operatorname{fl}_{32}(z_i-b)$ by $8192$ is exact. Integer rounding adds at most half a tick, while $1/256$ covers the subtraction rounding error. These arguments use round-to-nearest binary32 and the default scalar writer. They allow every finite teacher row consistent with the observations.

Set $\theta=\exp[s(H-L)]$ and $v=e_1-\theta e_7$, with $e_i$ the coordinate vectors. Before any purchase, every compatible teacher satisfies $p\cdot v\le0$. In a distinguishing reply the allowable upper endpoint for $z_1-b$ drops by at least $15s$. Since $p_7\ge1/7$, every teacher compatible with that reply satisfies
$$
 p\cdot v\le-\eta,\qquad \eta=\theta(1-e^{-15s})/7.
$$
The real original row has $B=p\cdot v$ in $(-4.686\cdot10^{-7},-4.685\cdot10^{-7})$ and $\eta/24$ is in $(6.6050\cdot10^{-6},6.6051\cdot10^{-6})$. The signs and strict comparisons can be checked by the rational Taylor bounds in the companion script. On 24 documents the all-original mean equals $B$ and one distinguishing reply bounds the mean by $-\eta/24<B$.

Finite candidate logits realize $\ln(q_b/q_a)=80v-C$ with $C=-.00038$. Set $q_a(7)=1/8$ and
$$
 q_a(1)=\frac{\exp(C)-1+[1-\exp(-80\theta)]/8}{\exp(80)-1}.
$$
Distribute the remaining positive mass uniformly among the other five coordinates and set $q_b=q_a\exp(80v-C)$. Both distributions sum to one. Their log probabilities have absolute value below 90. Rounding each candidate logit to binary32 changes each coordinate by at most $2^{-18}$. The log normalizer changes by at most the same amount, so the signed gap moves by at most $2^{-16}$ for every compatible teacher. The two strict decisions below survive this rounding. At $\tau=10^{-4}$ the all-original gap exceeds $0.0003425$, while the rigorous upper bound once any distinguishing reply arrives is below $-0.0001484$. Every document may consist of four copies of the row. Fixed tokens and row headers can be shared by all scenarios. Additional genuinely different rivals can place sufficiently small positive probabilities on coordinate 7. Its probability is always at least $1/7$, so those rivals are uniformly inferior to the fixed recommendation on the common prefix.

Finally, put the $r$th alternative in exactly one document $i$. Reading that one document to depth $D_r$ gives a physically valid certificate against all rivals. Before it has been read that far, observations are also consistent with an all-original panel which violates the tolerance. Hence the least sufficient cost is **exactly** $D_r$. Correctness includes rejecting the all-original panel and accepting every certifiable alternative. The all-original path must expose every unresolved possible witness. The same distribution proportional to $a_rD_r$ over the $24\times4$ legal alternatives therefore gives an expected competitive ratio of at least 19 for some native input. The block rule above attains 19 when the checker recognizes the stated physical inequalities, in particular when using exact feasible-set tests. Repeated or batched reads can only delay completion relative to a path that purchases distinct stages one at a time. If an implementation uses wider intervals that miss these certificates, its own hindsight comparator must be evaluated for that implementation.

The bound is an information-interface result for allowable teacher and candidate logits. It makes no assertion that a released parameter checkpoint produces these prescribed rows. It charges incremental plane transfers and excludes cost-free teacher recomputation or side information about which scenario occurred. For larger finite panels the same witness argument with a re-centered and, if needed, rescaled candidate contrast applies whenever $-\eta/N<B$. The displayed parameters satisfy that inequality up to $N=338$. No general native sharpness claim for all document counts is needed for the 24-document result.

## Closest results and limits

The single-hidden-stage problem is expanding search on a rooted graph with one path per document. Angelopoulos, Dürr and Lidbetter give the single-edge equal-length star bound, general tree algorithms and weighted hiding distributions. Their comparison charges the distance to a single hidden vertex. Minimum certificates with imprecise queries also appear in work on sorting under uncertainty. Here one execution must verify a fixed recommendation against several rivals, and actual native headers constrain which branches exist. The grouping calculation gives an explicit order for the registered byte prices and the native construction tests whether an uncertainty lower bound survives those headers. No new general graph-search or relaxation theorem is claimed. [Expanding search](https://arxiv.org/pdf/1602.06258) · [Sorting with uncertainty](https://doi.org/10.1016/j.tcs.2021.03.021) · [llama.cpp b13032 writer, lines 67–100](https://github.com/ggml-org/llama.cpp/blob/b13032/tools/perplexity/perplexity.cpp#L67-L100)

The factors are poor worst-case guarantees even at 24 documents. They establish a limit on a uniform promise and give finite-budget comparators for observed sufficient sets. Whether mixed-precision reading saves bytes on the registered real panels requires separate measurements. Those outcomes were not used here.

Condon, Deshpande, Hellerstein and Wu also study randomized test ordering against a hindsight minimum in an adversarial filter pipeline. The connection with precedence-constrained tests is discussed in the expanding-search paper. These results provide the appropriate algorithmic context for the schedule calculation. The native shared headers, four distinct delayed replies, and preservation of strict KL decisions after binary32 candidate rounding are the format-specific parts. [Filter ordering](https://www.cs.ubc.ca/~condon/papers/pods338-condon.pdf)

For the closest discrete majorization precedent, Dahl's Theorem 2.1 identifies the vertices of the ordinary principal majorization ideal with interval means. Kleiner, Moldovanu and Strack's Theorem 1 gives the analogous interval averages for monotone functions. Our weighted finite-dimensional proof identifies the same operation with a randomized block's expected byte cost. The cited expanding-search Lemma 1 already supplies the prefix adversary. A subsequent independent review identified the exact series-parallel scheduling theorem of Queyranne and Wang (1991). The arbitrary-price minimax value follows from that theorem by specializing its completion-time inequalities. The explicit common-block construction and the byte-level KL realization supply separate results. [Full derivation from prior work](RELATED-AND-AUDIT.md). [Dahl, 2001](https://www.sciencedirect.com/science/article/pii/S0024379501002683)

## Reproducibility

[The online policy](policy.py) accepts incremental-reveal and certificate callbacks. The caller owns the paid storage and recomputes the same fixed-incumbent check after each purchase. [The synthetic checks](check_progressive.py) require only the Python standard library and open no model data. From this directory run `python -B check_progressive.py`. The script checks 15,945 fixed-budget probabilities, all 70 legal two-document schedules, every branch of the constructive midpoint decomposition on 363 price menus, all 96 native witness locations and depths, and the numerical margins using rational Taylor bounds. The original all-negative panel is the 97th scenario.

To exercise the published scalar writer directly, use `python -B check_progressive.py --source PATH/TO/perplexity.cpp --compiler g++` (or supply `zig c++`). The script verifies the b13032 source SHA-256, extracts its original integer conversion and row writer unchanged, compiles them in a temporary directory, and prints the two FP32 header fields and seven codes for all five rows. The displayed hex excludes the optional trailing padding word. The SHA-256 used to authenticate this public source is independent of the hidden panel. [Double-column LaTeX text](progressive-result.tex)

The tested Windows command used `--source PATH/TO/perplexity.cpp --windows-zig PATH/TO/zig.exe` with Zig 0.13.0. It compiles the upstream functions to x86-64 Windows machine code, supplies scalar min/max and byte-copy helpers, and calls UCRT for `expf` and `log`. All 22 bytes per row matched the independent numerical replay. The two headers in memory order were `0000003952f214c1` in every row. This executes the numerical writer without rerunning GGUF inference.
