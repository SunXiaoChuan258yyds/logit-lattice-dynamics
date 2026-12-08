# Native witness with an exact power-of-two contribution

The pinned b13032 Windows scalar row writer and scorer give a contribution of exactly $2^{-11}$ to the inferior action at a mismatched active coordinate. Each row uses 124,160 vocabulary pairs. The teacher chooses one logit 0 per pair and assigns the other $-128$. Each candidate chooses one logit 0 per pair and assigns the other $-60.625$. In a neutral pair both files choose the same zero slot as the teacher. All statements refer to the scalar source extract, disabled floating-point contraction, and the UCRT identified in the [physical certificate](certificate.json). [Upstream implementation](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/tools/perplexity/perplexity.cpp#L78-L247).

Every candidate row has $H=124160$ unit exponentials. The sum of all suppressed exponentials is below $2^{-53}$, and the scalar binary64 sum in any allowed vocabulary order equals $H$. At most one suppressed term precedes the first unit. The executable returns $C=6149545/524288$, active log probability $-C$, and $p=8855603/2^{40}$. The full active mass is $4294967455/2^{32}<1.01$.

Independently, binary32 round-to-nearest gives

\[
   60.625-C=\frac{25635415}{524288}
   \longmapsto \frac{3204427}{65536},\qquad
   \operatorname{fl}_{32}\!\left(\frac{3204427}{65536}+C\right)=\frac{485}{8}.
\]

The exact product is $2^{-11}+159/2^{43}$. The positive half-ulp above $2^{-11}$ is $2^{-35}$, which exceeds $159/2^{43}$, so the final binary32 product equals $2^{-11}$. At logit 0 the product is zero. Thus every reduction of these nonnegative terms with $NH\le 2^{53}$ is exact through both row and panel addition. Division by the common exactly represented $N$ changes the contrast by at most $(485/8)2^{-53}$, since the sum of the two exact means is at most $485/8$. This conclusion concerns these dyadic witnesses.

The actual C++ routines returned the extreme pairs $(485/8,0)$, $(0,485/8)$ and the alternating pair $(485/16,485/16)$. A separate three-row construction repeats seven signs 53,211 times each across row boundaries and fills the three residual vocabulary pairs with neutral coordinates. Its exact panel contrast is $53211/2048$. The certificate records the raw row and candidate hashes, source and binary fingerprints, and both primary scores of every fixture.

Run `python -B audit.py` in this directory to reproduce the certificate on the pinned runtime. The `--save` option replaces the local JSON after all checks succeed.
