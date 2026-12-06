# Exploratory replay of the teacher's effective BF16 activations

On the 192-row SmolLM2 EWT panel, 1,152 bytes per row sufficed to reconstruct all 49,152 native teacher logits exactly. The stored payload comprises the teacher's 576 post-normalization activations rounded to BF16. A reader with the original 56,623,104-byte shared output matrix and the matching CPU kernel performs one additional full teacher-head projection per row. The resulting teacher probabilities can score every future candidate whose probabilities are available, including models with different output heads. This control was introduced after the original preregistration. Its precision and interface assumptions differ from the preregistered FP16-hidden replay. [Native data source](RANK_NATIVE_SOURCE.md) · [Numerical summary](../results/candidate-controls/summary.json)

## Kernel and independent reconstruction

The SmolLM2 graph uses the normalized final hidden state as the input of the tied output projection. The pinned GGML CPU implementation sets the BF16 matrix dot-product input type to BF16. For this case the x86 AVX2 BF16 tinyBLAS specialization accepts a BF16 right operand and uses floating-point accumulators. The fallback dot kernel also widens BF16 elements into FP32 lanes. The library's conversion uses round-to-nearest with ties to even. A specific reduction order depends on the kernel dispatch and shape. [Model graph](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/src/models/llama.cpp#L214-L226) · [CPU type table](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/ggml/src/ggml-cpu/ggml-cpu.c#L404-L408) · [Packing and dispatch](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/ggml/src/ggml-cpu/ggml-cpu.c#L1395-L1497) · [BF16 tinyBLAS](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/ggml/src/ggml-cpu/llamafile/sgemm.cpp#L4436-L4461) · [BF16 conversion](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/ggml/src/ggml-impl.h#L726-L739)

The replay loads only the serialized BF16 row, widens its values exactly to FP32, and supplies them to a standalone `ggml_mul_mat` graph with the reference matrix, the original b13032 Alder Lake backend and batches of 32. All 9,437,184 teacher logits matched their native FP32 outputs bit for bit. All 1,344 candidate-by-row KLs and all 21 mean pair gaps were consequently reproduced exactly in the independent scorer. Across all fixed-head candidates the same experiment also reproduced their individual logits exactly. The default Q8_0 heads introduce a different activation conversion. Their native logits could be reproduced from their own FP32 hidden rows and their own Q8_0 matrix; pre-rounding those candidate hidden rows to BF16 produced maximum discrepancies of 0.386 and 0.389 logit units. All reductions here are specific to the measured CPU build. [Full-coordinate residuals](../results/candidate-controls/kernel-residuals.csv) · [Candidate scores](../results/candidate-controls/candidate-losses.csv)

## Portable projection with a radius

A second control spends 1,156 bytes per row. The first 1,152 bytes store the same BF16 activations. The last four store an upward-rounded bound on the total variation distance between the true teacher probabilities and the distribution reconstructed by binary64 matrix multiplication. If $z$ is the native teacher logit row, $u=W h_{\rm BF16}$ is the reconstructed row and $e=z-u$, then

$$
\operatorname{TV}(\operatorname{softmax}z,\operatorname{softmax}u)\leq \tfrac14(\max_i e_i-\min_i e_i).
$$

Indeed, along $p_t=\operatorname{softmax}(u+t e)$ the derivative has entries $p_{t,i}(e_i-\mathbb E_{p_t}e)$. Its half $\ell_1$ norm is at most one quarter of the range of $e$, by Cauchy–Schwarz and the variance bound for a bounded variable. Integration yields the inequality. The encoder allows for dot-product error in the binary64 projection at both ends; the reader brackets the candidate log-normalizers and controls the effect of teacher total variation by the oscillation of the two candidates' logit difference. [Scoring and outward error allowances](../experiments/rank_hidden_control.py)

Across the 192 rows, measured total variation averaged $4.66\times10^{-7}$ and reached $1.37\times10^{-6}$. The maximum stored radius was $6.65\times10^{-6}$ after rounding upward to the displayed precision. All 21 corpus-mean difference intervals excluded zero with the correct sign. These orders include candidate pairs with distinct readouts: the replay uses only the teacher's original head to reconstruct its probability distribution. [Pair intervals](../results/candidate-controls/pair-orders.csv)

Reproduce the check after collecting the EWT rows on a CPU that supports the recorded Alder Lake library. The outputs include both serialized packets, the full-coordinate projection residuals, and candidate and pair measurements. The binary64 and native-kernel readers both require access to the teacher's hidden state and head at encoding or replay. A teacher that releases only top-K probabilities does not expose these inputs.

```powershell
python experiments/rank_hidden_control.py --cache build/native-ranking --out results/candidate-controls
```
