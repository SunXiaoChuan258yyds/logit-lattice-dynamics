# A signed exponential bound for a fixed output matrix

Let \(z\) be a finite float32 teacher logit vector, \(W\) the exact matrix represented by the public weight words, and \(q_a,q_b\) the distributions of two actual candidate outputs at the same context. The forward-KL difference \(D(p\|q_a)-D(p\|q_b)\), with \(p=\operatorname{softmax}(z)\), equals \(\sum_i p_i\log(q_{bi}/q_{ai})\). For any threshold \(g\) and lower bounds \(c_i\le\log(q_{bi}/q_{ai})-g\), positivity of
\[
  \sum_i c_i e^{t_i},\qquad t_i=z_i-f-16 ,
\]
certifies that the difference exceeds \(g\). Here \(f\) is the common floating-point clipping floor used by the native writer. Normalization cancels from this sign. Reverse the two candidates to prove the other orientation. An interval straddling both thresholds states what its bounds fail to exclude; to prove both signs attainable in the independent-coordinate relaxation, exhibit two feasible endpoints of that relaxation, or certify its exact two optima.

For every observed native high code \(k_i\) at width \(b\), let \(m=2^{16-b}\) and \(s\) be the retained positive float32 scale. Under the supported b13032 round-to-nearest contract the enlarged code intervals are
\[
 I_i=[s(k_i m-\tfrac12-\tfrac1{32})-16,\
        s((k_i+1)m-\tfrac12+\tfrac1{32})-16].
\]
Replace the lower endpoint by \(-\infty\) for \(k_i=0\). Use the complete high code vector, including zero codes. Unsupported, nonfinite and zero-scale records are reported. The inequalities ignore the stored minimum-log-probability word. Satisfying them is necessary for the full stock message; matching them alone cannot witness byte equality. [Native writer and existing error proof](../native/NATIVE-CACHE.md)

Put \(A=[W,\mathbf 1]\). An output compatible with a rowwise tube has \(t=Ax+e\) for \(x=(h,a)\in\mathbb R^{d+1}\) and \(|e_i|\le E_i\). A floating common offset is harmless because \(a\) includes the unknown floor and any affine fit offset. In the four-byte protocol \(E_i=\epsilon\). The actual fitted coefficients do not appear at the reader.

**Proposition.** For any vector \(\lambda\) with \(A^{\mathsf T}\lambda=0\), a lower bound for the signed sum, simultaneously for all such \(t\), is
\[
  L=\sum_i \inf_{v\in I_i}\{c_i e^v-\lambda_i v\}
       -\sum_i|\lambda_i|E_i .
\]
Indeed, add and subtract \(\sum_i\lambda_i t_i\) in the signed sum. The remaining linear term is \(\lambda^{\mathsf T} e\), bounded below by the negative penalty. Feasibility of the observed teacher follows from the writer's independent certificate, or from a proof covering the actual terminal kernel for stock-only inference. Thus an empty relaxed set cannot produce a vacuous empirical success. The choice \(\lambda=0\) gives the minimum of the signed sum under the independent coordinate intervals, treating a zero weight as a possible limiting value for a clipped coordinate.

For a finite interval and \(c_i\le0\), the minimum occurs at an endpoint. For \(c_i>0\) the objective is convex; compare its endpoints and the interior point \(\log(\lambda_i/c_i)\) when \(\lambda_i>0\). A verifier can avoid trusting a numerical logarithm. At any computed in-interval trial point \(r\), the tangent to \(c_i e^v\) is a global lower bound; the infimum of this tangent minus \(\lambda_i v\) is the smaller of its two endpoint values. On a clipped interval with \(\lambda_i=0\), the infimum equals \(0\) for \(c_i\ge0\) or \(c_i e^{\sup I_i}\) otherwise. These formulas also cover zero coefficients and single-point intervals. Interval exponentials and outward sums certify the sign. The solver may use ordinary floating-point algebra to propose a dual; that algebra alone cannot prove the nullspace condition.

**Verification with nonzero dual residual.** Suppose a fixed subset \(S\) has finite intervals and the physical error has the componentwise bound \(|e_i|\le u_i+G_i|x|\), where \(u,G\ge0\) and the offset column of \(G\) is zero. Choose any approximate center \(x_0\), any matrix \(C\) with \(d+1\) rows and \(|S|\) columns, and define
\[
 r_i=\max_{v\in I_i}|v-A_i x_0|,\quad
 K=|I-C A_S|+|C|G_S,\quad
 v_0=|C|\,(r+u_S+G_S|x_0|).
\]
If a verified upper bound \(k\) for \(\|K\|_\infty\) is below one, every feasible \(x\) satisfies \(\|x-x_0\|_\infty\le H=\|v_0\|_\infty/(1-k)\). To see this, write \(x-x_0=(I-C A_S)(x-x_0)+C(t_S-e_S-A_Sx_0)\), take absolute values and the maximum norm. This includes rank and offset identifiability in a single check. A failure of this sufficient test is inconclusive.

Now use any finite dual proposal and let \(w=A^{\mathsf T}\lambda\), \(E_i=u_i+G_i(|x_0|+H\mathbf 1)\). To its separable lower bound add
\[
 w^{\mathsf T}x_0-H\|w\|_1-\sum_i|\lambda_i|E_i.
\]
The identity \(\lambda^{\mathsf T}t=w^{\mathsf T}x+\lambda^{\mathsf T}e\) proves this correction for every compatible hidden state. Directed bounds on reductions and matrix products (or exact dyadic arithmetic) must include residual roundoff. With \(\lambda=0\) no inverse certificate is needed. One can instead correct a nearly-null dual on an invertible set of bounded anchor rows and verify the correction without using any empirical hidden norm.

**Physical and augmented hypotheses.** If the terminal operation multiplies fixed F16 rows by a single shared F16 operand, forms every ordinary product in binary32 or wider, and accumulates through at most \(m\) such roundings per path, the usual no-overflow bound is \(|e_i|\le\gamma_m\sum_j|W_{ij}h_j|\), with \(\gamma_m=mu/(1-mu)\) and \(u=2^{-24}\). Finite F16 products are exactly representable in binary32, including their smallest possible nonzero magnitude; a sum of these dyadics cannot incur FP32 underflow. When actual FP32 operands may be subnormal or flushed, the bound requires the relevant absolute underflow allowance and a proof of the actual accumulation path. A quantized activation, unproved fusion, output rescaling, bias or extra dot algorithm cannot be folded into this formula without analysis. The pinned CPU source includes tiled, specialized and generic multiply branches before or instead of the scalar dot. The host model and GGUF tensor tag do not identify the selected path. [Pinned CPU dispatch](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/ggml/src/ggml-cpu/ggml-cpu.c) · [Pinned native dot implementations](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/ggml/src/ggml-cpu/vec.cpp) · [Jeannerod and Rump, inner-product error bounds](https://www.tuhh.de/ti3/paper/rump/JeaRu13.pdf)

For the four-byte encoder, let \(\widehat h\) be any candidate-blind set of binary16 coefficients, let \(\widehat z\) be its reconstructed float32 vector, and verify \(|\widehat z_i-W_i\widehat h|\le\eta_i\) for every token. Any common scalar \(a_0\) is allowed. Round a proved upper bound for \(\max_i(|z_i-\widehat z_i-a_0|+\eta_i)\) upward to binary32 and send that single number. Every encoder input producing this message has some witness in the tube. The bound has no dependence on future candidates or a distributional assumption about other rows. It certifies an augmented transcript. The earlier public-head experiment sent the fitted coefficients themselves and an observed TV error, and that is a different access and byte contract. [Earlier physical cache protocol](../public-head/PROTOCOL.md)

General convex and concave softmax relaxations and affine output-logit subspaces have established precedents. Here cancellation of the normalizer reduces a threshold on an actual KL comparison to a separable signed sum; candidate-specific dual multipliers couple its native code intervals through the exact GGUF matrix. The empirical question is how often that dependence changes a certified decision at fixed width and declared side cost. [Wei et al., AISTATS 2023](https://proceedings.mlr.press/v206/wei23c.html) · [Yang et al., ICLR 2018](https://arxiv.org/abs/1711.03953)

