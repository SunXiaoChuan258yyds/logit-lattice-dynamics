# Which probabilities should a uniform-tail packet retain?

A writer knows a positive probability vector \(p\) on \(V\) tokens. A packet stores \(k\) token IDs and \(k\) exceptional values, at the same cost per ID–value pair. The other \(m=V-k\) tokens share one decoded logit. Distortion is \(D(p\|q)\) in nats after the decoder normalizes the entire row. Throughout, \(0\le k<V\). With \(k=V\) there is no shared value.

## Real-valued exceptions and shared value

For any set \(T\) of \(m\) tokens sharing a value, put \(P_T=\sum_{i\in T}p_i\). The optimal reconstruction \(q^T\) has \(q^T_i=p_i\) outside \(T\) and \(q^T_i=P_T/m\) on \(T\). Its loss is

\[
C(T)=\sum_{i\in T}p_i\log p_i-P_T\log(P_T/m)
    =P_T D\bigl(p(\cdot\mid T)\,\|\,\mathrm{Unif}(T)\bigr).
\]

Indeed, for every positive reconstruction \(q\) that is constant on \(T\),

\[
D(p\|q)=C(T)+D(q^T\|q).
\]

To see this, subtract \(C(T)\) and sum \(p_i\log(q^T_i/q_i)\). The log ratio is constant on \(T\), and \(p\) and \(q^T\) assign it the same total mass. This proves optimality and uniqueness of \(q^T\) for that support.

**Optimal support.** Write \(x_1\le\cdots\le x_V\) for the sorted probabilities. At least one optimal \(T\) is a length-\(m\) consecutive window. Thus some optimal packet stores \(j\) smallest and \(k-j\) largest entries, for \(0\le j\le k\).

For a direct proof, write \(d(x,c)=x\log(x/c)-x+c\). The minimum over \(c>0\) of \(\sum_{i\in T} d(p_i,c)\) equals \(C(T)\) and is attained at \(c=P_T/m\), as follows by differentiating. Start with a globally optimal pair \((T,c)\). For the fixed \(c\), choose the \(m\) smallest values of \(d(p_i,c)\). Since \(d(x,c)\) decreases up to \(c\) and increases thereafter, these tokens may be chosen consecutively in sorted order, resolving any boundary ties accordingly. Replacing \(c\) by their mean can only decrease the loss. Global optimality gives equality.

For \(j=0,\ldots,k\) compute

\[
P_j=\sum_{r=j+1}^{j+m}x_r,\qquad
C_j=\sum_{r=j+1}^{j+m}x_r\log x_r-P_j\log(P_j/m).
\]

The global minimum is \(\min_j C_j\). The ordinary top-\(k\) packet is optimal exactly when \(C_0=\min_j C_j\), and its loss above the optimum is \(C_0-\min_j C_j\). Prefix sums give a constant-time score per window. An alternative requiring only \(O(V+k\log(k+1))\) comparisons and arithmetic operations uses linear selection, sorts the smallest and largest \(k\) entries, and updates the two window sums by removing \(x_{j+1}\) and adding \(x_{j+m+1}\). When \(2k>V\), sorting all entries meets the same bound. For numerical work, sum the first window directly and rescore nearly tied minimizers with higher precision. Token-ID ordering within tied probabilities can reproduce a specified top-\(k\) packet. Equal probabilities leave the mathematical score unchanged.

For \(p=(.01,.495,.495)\) and \(k=1\), storing the smallest probability reconstructs \(p\) exactly. Storing a largest one leaves two unequal probabilities in the shared tail and has positive loss. Perturbing the two equal entries in opposite directions gives strictly ordered examples with arbitrarily large loss ratios by continuity.

### A sufficient condition for ordinary top-\(k\)

If \(x_{i+1}/x_i\) is nondecreasing in \(i\), then \(C_0\le C_1\le\cdots\le C_k\) for every \(k\). This covers finite geometric rank distributions and decreasing Zipf probabilities proportional to \((r+b)^{-\alpha}\) for \(\alpha>0,\ b>-1,\ r=1,\ldots,V\).

Let \(u\) and \(v\) be two successive windows, each normalized to sum to one. The ratios \(v_i/u_i\) are nondecreasing. For any suffix, their \(u\)-weighted mean on that suffix is at least their mean on the whole window, which equals one. Hence \(v\) places at least as much mass as \(u\) on every suffix. Both vectors are nondecreasing, so \(v\) majorizes \(u\). Convexity of \(x\log x\) yields \(D(v\|\mathrm{Unif})\ge D(u\|\mathrm{Unif})\). The mass of the second window is also at least that of the first. Multiplying by the respective window masses proves the claim. In particular, the global comparison above remains valid when the sufficient condition fails.

## Physical finite-value packets

**Freely chosen common codebook.** Suppose each stored exception may take any value from the same finite set of logits. A tail logit is fixed or may come from a common alphabet independent of the selected IDs. A global optimum still has a consecutive tail. Fix the multiset of all decoded logits in an optimal packet. Permuting the logits preserves \(\log\sum_i e^{a_i}\), and pairing sorted \(a_i\) with sorted \(p_i\) maximizes \(\sum_i p_i a_i\) by the rearrangement inequality. All \(m\) copies designated as tail may be placed together within the block of equal logits. The packet remains feasible because the exception codes can be reassigned to any token. For this problem the real-valued \(C_j\) are lower bounds. Determining the winning window also requires optimizing the finite values.

**Deterministic cast in the existing packet.** The writer in \(\mathtt{experiments/encoder\_whole.py}\), function \(\mathtt{half\_tail}\), assigns each exception \(\mathrm{RN}_{16}(\log p_i)\) and writes \(\mathrm{RN}_{32}(\log(P_T/m))\) for the shared value. Here \(\mathrm{RN}\) denotes binary nearest rounding with ties to even. If this rule is retained when varying the IDs, the optimal finite packet can have a nonconsecutive tail.

For a six-token example with \(m=3\), take

\[
p=(16653,16658,16661,16670,16671,16687)/100000 .
\]

Among all 20 choices the unique minimum uses \(T=\{2,3,5\}\). Its loss is in \((5.14807708339,5.14807708340)\,10^{-8}\) nat. The runner-up and best window is \(\{3,4,5\}\), with loss in \((5.19061055545,5.19061055546)\,10^{-8}\) nat. The difference is small in absolute units. It settles the structural question for the actual casting prescription.

The following interval calculation checks the two enclosures, all 20 supports and every nearest-rounding decision. All the log probabilities and tail logits in this example lie strictly between \(-2\) and \(-1\), where the FP16 and FP32 grid spacings are \(2^{-10}\) and \(2^{-23}\).

~~~python
from itertools import combinations
from mpmath import iv

iv.dps = 50
weights = (16653, 16658, 16661, 16670, 16671, 16687)
p = [iv.mpf(w) / sum(weights) for w in weights]

def nearest(value, fraction_bits):
    assert value > -2 and value < -1
    scale = 2**fraction_bits
    scaled = value * scale
    integer = round(float(scaled.mid))
    half = iv.mpf(1) / 2
    assert scaled > integer - half and scaled < integer + half
    return iv.mpf(integer) / scale

head = [nearest(iv.ln(x), 10) for x in p]

def score(tail):
    t = nearest(iv.ln(sum(p[i] for i in tail) / len(tail)), 23)
    logits = [t if i in tail else head[i] for i in range(len(p))]
    log_z = iv.ln(sum(iv.exp(a) for a in logits))
    return log_z + sum(x * (iv.ln(x) - a) for x, a in zip(p, logits))

scores = {tuple(i + 1 for i in t): score(t) for t in combinations(range(6), 3)}
first, second = (2, 3, 5), (3, 4, 5)
assert scores[first] > iv.mpf("5.14807708339e-8")
assert scores[first] < iv.mpf("5.14807708340e-8")
assert scores[second] > iv.mpf("5.19061055545e-8")
assert scores[second] < iv.mpf("5.19061055546e-8")
assert scores[first] < scores[second]
assert all(scores[second] < z for s, z in scores.items() if s not in (first, second))
~~~

**A usable certificate.** Let \(L_*=\min_j C_j\), let \(L_{\rm packet}\) be the KL after encoding and decoding any candidate, and let \(L_{\rm finite}^*\) be the best realizable loss under the same \(k\) and uniform-tail format. Then

\[
0\le L_{\rm packet}-L_{\rm finite}^* \le L_{\rm packet}-L_*.
\]

For a realization of an ideal winning support \(T\), the right side equals \(D(q^T\|q)\), which can be computed directly on the \(k\) individual entries and the single aggregate tail mass. More generally, for any candidate its excess above \(L_*\) splits into \(C(T)-L_*\) and \(D(q^T\|q)\). Report the support gain, the decoded KL, and this upper bound separately. At a budget \(b\), \(L_*>b\) proves infeasibility, while \(L_{\rm packet}\le b\) supplies a feasible packet. A decision within floating-point uncertainty requires sufficiently tight enclosures.

## Nonuniform shared residual

Suppose that the decoder instead assigns tail probabilities in proportion to known positive weights \(w_i\) and can represent the other entries exactly. For fixed \(T\) its optimum is \(q^T_i=P_T w_i/W_T\) on \(T\), where \(W_T=\sum_{i\in T}w_i\). The same KL decomposition follows since \(q^T_i/q_i\) is constant on \(T\) for any reconstruction with this residual shape. Setting \(r_i=p_i/w_i\) gives

\[
C_w(T)=\min_{c>0}\sum_{i\in T} w_i d(r_i,c),\qquad c=P_T/W_T\ \text{at the minimum}.
\]

For fixed \(c\), choose the \(m\) smallest **weighted** values \(w_i d(r_i,c)\). This gives an exact one-dimensional variational formula by minimizing their sum over \(c\in[\min_i r_i,\max_i r_i]\). Contiguity in sorted \(r_i\) can fail even when both arrays are strictly positive.

Take \(w=(1,100,100,1)\), \(z=(1,2,3,4)\), \(p_i=w_i z_i/505\), and \(m=3\). Multiply the objective by \(505\) and use the raw ratio coordinates \(z\), which is valid since \(d(ax,ac)=a\,d(x,c)\). Both consecutive triples contain 2 and 3. Their two contributions alone are at least \(100[d(2,2.5)+d(3,2.5)]\ge100/12\), because the optimal center of that pair is \(2.5\) and \((x\log x)''\ge1/3\) on \([2,3]\). For the nonconsecutive triple with ratios \(1,2,4\), the center \(2\) gives the upper bound \(d(1,2)+d(4,2)=3\log 2-1<2\).

## Relation to earlier work

The real-valued window result specializes one-center trimmed Bregman clustering to equal empirical masses at the scalar observations \(p_i\), with retained fraction \(m/V\). Proposition 1 of Banerjee et al. gives the arithmetic-mean center. Section 2, Lemma 3 of *Robust Bregman Clustering* gives the fixed-center nearest-point trimming result used above. Nielsen and Nock give constant-time interval costs from cumulative sums for one-dimensional Bregman clustering. The real-valued window scan follows directly from these results. [Banerjee et al., Proposition 1](https://jmlr.org/papers/volume6/banerjee05b/banerjee05b.pdf) · [Brécheteau, Fischer and Levrard, Lemma 3](https://arxiv.org/abs/1812.04356) · [Nielsen and Nock, Section III](https://arxiv.org/abs/1403.2485)

Top-\(k\) storage with a uniform tail already appears in a public teacher-logit scoring implementation. Anshumann et al. analyze sparse targets for student training, including top-\(k\) after renormalization and importance sampling. Their target and metric differ from the forward KL of a single deterministic reconstruction here. These sources support using the cache format and the ideal clustering result as baselines. The common-codebook extension is an application of rearrangement. The finite-writer example and residual-shape example delimit the cache claims. This targeted source check, completed December 6, 2026, does not establish publication priority for either example or the rank-ratio sufficient condition. [mlx-kld scoring rule](https://github.com/asher/mlx-kld#how-scoring-works) · [Anshumann et al., ACL 2025](https://aclanthology.org/2025.acl-long.885/)
