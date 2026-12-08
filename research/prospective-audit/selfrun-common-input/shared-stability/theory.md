# Bounds with a common head and a physical pure record

Let z be a native logit row, p its exact softmax, and K and T the paid and omitted IDs in its pure file. Let z′ be a possible teacher with the same pure bytes. For candidate raw logits a and b, put d=b−a and c=log Z(a)−log Z(b). The loss of a minus that of b under z′ is c+E_{p′}d. The existing offset or pinned AVX2 decoder bounds the peak-relative weights on K by lⱼ≤w′ⱼ≤uⱼ and their total over the full vocabulary by 0<L≤S′≤U. Thus p′ⱼ=w′ⱼ/S′ on K. The reader handles the documented last-bit subtraction error in d through its outward interval for c. [Physical qeval contract](../census/qeval-certificate/qeval_bounds.py)

For any real number t, define N(t)=Σ_{j∈K} max(lⱼ(dⱼ−t),uⱼ(dⱼ−t)) and G(t)=t+max(N(t)/L,N(t)/U). If the conditional tail mean under z′ is at most t, then E_{p′}d≤G(t). Indeed the difference from t on the tail is nonpositive, and the retained contribution to the difference from t equals Σ_{j∈K}w′ⱼ(dⱼ−t)/S′. This also explains how to replace the tail inequality by an upper bound on its positive excess.

## Oscillation of the emitted logit change

Suppose maxⱼ(z′ⱼ−zⱼ)−minⱼ(z′ⱼ−zⱼ)≤r. On T the conditional distribution is proportional to pⱼsⱼ with 1≤sⱼ≤A=exp(r), since an additive constant cancels. Its largest possible mean is the maximum, over all prefixes I of the omitted tokens sorted by decreasing dⱼ, of

```text
(Σ_T pⱼdⱼ + (A−1)Σ_I pⱼdⱼ) / (Σ_T pⱼ + (A−1)Σ_I pⱼ).
```

At the optimum mean t, taking sⱼ=A when dⱼ>t and sⱼ=1 when dⱼ<t maximizes the numerator minus t times the denominator. Ties do not affect that residual. Substituting an upper bound for this optimum as t in G(t) gives a nonlinear certificate on the entire perturbation region. It accounts for the changed softmax denominator exactly at the distributional level. Intersecting with the paid constraints and relaxing row coupling makes it a sufficient test for every shared output matrix whose actual emitted rows meet the stated r. The computation uses the full authentic tail distribution. It is available to an auditor with the reference checkpoint or rows, beyond the pure record alone.

The implementation picks a trial t by bisection on sorted prefix sums. It then bounds H(t)=Σ_T pⱼ(dⱼ−t)+(A−1)Σ_{dⱼ>t}pⱼ(dⱼ−t) separately, and uses t+max(0,H_upper)/P_lower with P_lower≤Σ_T pⱼ. The ratio A is rounded upward using 60-digit decimal exponentiation and adjacent endpoints. For these rows the certified probability intervals' relative widths divided by their midpoints are below 2⁻³⁴. Each positive prefix mass and absolute signed-moment error from binary64 summation of at most 65,536 terms is bounded by γ₆₅₅₃₆=65,536u/(1−65,536u), with u=2⁻⁵³, times its mass or its mass times max|d|. These input and accumulation errors, plus the rounded products and subtractions, are below the guard 2⁻³⁰ max(1,|t|,max|d|) multiplied by [approximate full tail mass + (A−1) × approximate prefix mass]. The final retained sums use outward endpoint products, depth-16 reductions and outward division. A separate calculation maximizes all sorted-prefix ratios explicitly and checks the final residual using different source-probability enclosures. [Uniform-region computation](trust.py) · [Independent evaluation](check.py)

For an exact real residual matrix B and fixed row vector h, the oscillation of hB is at most √2‖h‖₂‖B‖F. This follows by taking the difference of any two output columns and applying Cauchy–Schwarz to the scalar hB(eⱼ−eₖ), using ‖eⱼ−eₖ‖₂=√2. For z′=RN₃₂(z+hB), add an outward allowance 2⁻²²(max|z|+‖h‖₂‖B‖F)+10⁻⁴⁰ for the two binary32 output roundings. The resulting Frobenius ball certificate is much smaller than the measured weight perturbations. The emitted-logit certificate applies directly to native-kernel results and does not require an error model for quantized matrix multiplication.

## A candidate-independent tail statistic

The writer emits one binary32 upper bound M on Σ_{j∈T}pⱼ² using the published independent probability enclosures, outward squares, an outward sum and upward conversion to binary32. The four bytes encode a bound on squared absolute probabilities, including the tail's total mass. The protocol reads no candidates to produce them. A second implementation rechecks each emitted value using the other certified softmax evaluator.

For a future contrast d, the pure box yields a common upper bound C for every omitted p′ⱼ. For any real t and β>0 one has

```text
E_{p′}d ≤ G(t) + βM + Σ_{j∈T} max_{0≤v≤C} ((dⱼ−t)v−βv²).
```

Expand E_{p′}d about t, add and subtract βΣ_T (p′ⱼ)², and maximize each residual separately. For x=max(0,dⱼ−t), the maximum is x²/(4β) when x≤2βC, and Cx−βC² otherwise. The program chooses dual prices using only the packet, M and d, then recomputes the bound with directed rounding and intersects it with the existing pure-reader interval. Heuristic price quality only affects tightness. Different menus use the same twelve four-byte words. [Writer and reader](tail_moment.py) · [All eight decisions](moment.json)
