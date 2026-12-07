# Which of these teachers can a fixed decoder realize?

Fix all pretrained weights, rotary positions, the causal mask, an ordinary finite token prefix and inference settings. Let only the final teacher input embedding \(x\in\mathbb R^{576}\) vary. Interpret the released weights as real numbers. The scored candidate distributions \(q_A,q_B\) remain the two previously captured rows for LAMBADA-1790. This is the decision problem faced by a reader given those two fixed rows and the teacher observation.

### The reachable set

In a pre-RMS decoder, each residual sublayer at the last position has the form \(v\mapsto v+F(v)\). The fixed prefix cannot depend on this position. The last-position input to a residual branch passes through RMS normalization with positive epsilon and fixed finite gains. Its range has compact closure. Attention at fixed positions and SwiGLU on this closure are continuous and bounded. Thus \(F\) is bounded and continuous. For any target \(y\), the map \(v\mapsto y-F(v)\) sends the closed ball centered at \(y\) of radius \(\sup\|F\|\) to itself. Brouwer's fixed-point theorem gives a preimage of \(y\). Composition shows that the whole residual stack maps onto the last-position pre-normalization space.

This is an application of the pre-normalization surjectivity result of Jiang and Haghtalab, including their fixed-prefix induction, and also follows from Ding et al.'s bounded-residual theorem. The application here uses the image of the *final* RMS transform to decide whether particular cache-compatible teachers fall within the continuous-input class. SmolLM2-135M uses 30 Llama layers, 576 coordinates and positive RMS epsilon. [Jiang and Haghtalab, Theorems 3.1–3.2 and Appendix](https://arxiv.org/html/2508.19445v3) · [Ding et al., Theorem 2](https://arxiv.org/html/2506.07188v2) · [Released model configuration](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/main/config.json) · [Llama residual equations](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/llama/modeling_llama.py)

Write \(G=\mathrm{diag}(\gamma)\) for the final gains. All 576 entries in this file are nonzero. The image of \(v\mapsto Gv/\sqrt{\|v\|^2/576+\epsilon}\) is exactly
\[
\mathcal E=\{h:\|G^{-1}h\|^2<576\}.
\]
Indeed, given \(u=G^{-1}h\) with \(\|u\|^2<576\), take \(v=u\sqrt{\epsilon/(1-\|u\|^2/576)}\). The strict inequality follows directly for every finite \(v\). The public tied output matrix then produces logits \(Wh\).

### Checking an actual pair

The 1,540-byte observation fixes 128 token IDs and 128 saved binary32 log probabilities. The following construction treats those probability values as exact reals and also fixes \(\log Z=17.53676509857177734375\). It never varies the two captured candidate rows. Four public dyadic bracket points provide two line segments. In each segment the criterion \(\log Z-c\) changes sign, all 128 coordinates keep their target logits, and the top set stays strictly separated. Both segments lie strictly inside \(\mathcal E\). Each segment therefore contains an actual soft-input teacher state matching all 128 observations. The preference between the two captured files is opposite at the two roots. The fixed candidate rows, fixed precision and available teacher inputs are essential to this statement.

A second verifier uses the public F16 head as an integer array with unit \(2^{-24}\), the four input points with unit \(2^{-44}\), and an approximate right inverse rounded to unit \(2^{-30}\). Let \(A\) contain the retained rows and let \(B\) denote the rounded matrix. If \(e=\|I-AB\|_\infty<1\), the exact projection to the target rows changes an endpoint by at most
\[
\delta=\frac{\|B\|_\infty}{1-e}\,\|Ah-y\|_\infty,\qquad y_i=c+\log p_i .
\]
All matrix-product and correction bounds in this check are rational; half-precision weights and input coordinates are interpreted exactly. Explicit magnitude tests precede each integer dot product. Exponential and logarithm values are bracketed by adjacent 90-digit Decimal values and the sums and quotients are rounded outwards. Each corrected logit is within \(\|W\|_\infty\delta\) of the computed value. Convexity of the RMS ellipsoid and linear token differences cover the entire segment. The log partition is 1-Lipschitz in the logit maximum norm. Along a segment, the derivative of the score contrast in direction \(a\) is \(\mathrm{Cov}_p(\log q_B-\log q_A,a)\), of absolute value at most \(\mathrm{osc}(\log q_B-\log q_A)\,\|a\|_\infty\). This yields bounds on the unknown root without treating either floating-point midpoint as the solution. [Integer and Decimal verifier](exact_replay.py) · [Bracket points](rms-brackets.i64)

Suppose the contrast at one root is at least \(a>0\) and at the other at most \(-b<0\). A reader restricted to this observation and the two fixed candidate rows has worst-case excess at least \(\min(a,b)\) under deterministic choice and \(ab/(a+b)\) under randomized choice. Indeed, if it selects \(A\) with probability \(t\), the two expected excesses are bounded below by \(ta\) and \((1-t)b\). The roots support this decision bound with the archived real-valued top log probabilities and shared final gains. [First verifier](certificate.py) · [Fixed candidate rows](../head-conditioned/candidate-rows.json)

### Which inputs and which bytes?

A physical PyTorch/GGML pipeline rounds intermediate results. Applying it to the two numerical midpoint states checks a different condition. A changed sparse byte prevents that pair from proving a physical ambiguity. Likewise, two alternative soft inputs to the teacher generally change the candidate networks' outputs if all three networks are rerun on the new input. The theorem fixes the observed candidates. Requiring a common hidden prompt and rerunning all files, requiring discrete token strings, and requiring equality after full finite-precision inference are stronger experiments. The original deterministic checkpoint has a single result for any completely specified token input and backend. [Recorded backend comparisons](certified-rms.json)

The subsequent full-network witnesses, the matched 67-position independent replay, stock Transformers controls and common-input candidate reruns are tabulated in the [experimental report](README.md). The four publicly locked out-of-sample contexts have [separate results](../reachability-holdout/OUTCOMES.md).
