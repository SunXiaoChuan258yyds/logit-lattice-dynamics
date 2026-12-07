# One shared output layer

The restricted teacher class consists of a known matrix of native FP32 logits followed by one unknown permutation of the output IDs. Every ID ever attaining or exceeding a top-512 cutoff must remain fixed. Token IDs, candidate rows, padding and inputs remain fixed. A full-record query returns actual FP32 logits. A conventional cache reader does not possess the template. The zero- and one-query minima here pertain exclusively to this explicit restricted class and candidate pair.

## Results

|  | Qwen Artemis minus Unsloth | SmolLM2 block 26 minus block 8 |
|---|---:|---:|
| Positions / vocabulary | 168 / 248,070 | 236 / 49,152 |
| Common movable IDs | 217,417 | 25,299 |
| Original mean forward-KL difference | −0.01223304 | −0.00011353 |
| Registered single permutation | −0.00504951 | +0.00024983 |
| IDs moved by that permutation | 215,984 | 25,113 |
| Upper bound from independently reordering the common support in each row | +0.00048039 | +0.00077462 |

All differences are nats per token. The original candidate pairs and the 32 random / 32 targeted passes were fixed before shared-permutation outcomes were computed. The protocol was recorded at commit a6af5a1c71e83addcb8f60c9a9af509440c31dab in docs/SHARED_HEAD_PROTOCOL.md. Earlier dense, row-independent and point estimates were already known. Both witness searches used the dense teacher and candidate rows. The task of constructing the indistinguishable alternative thus had access to more information than a cache reader. This was a comparison between two fixed pairs; the other 28 SmolLM2 quantizations were outside this claim.

The Qwen assignment upper bound is below −0.00011422. Therefore no shared permutation on these channels makes Artemis worse than Unsloth and this pair needs zero reads under that prior. Componentwise swaps proposed after the SmolLM2 result reduced the map to 3,042 disjoint transpositions, 6,084 channels (12.38% of the vocabulary) and 12,168 bytes of little-endian uint16 IDs. Its gap is +0.00010202481; the compact map was optimized on this panel and was not preregistered. The checkpoint was frozen. The constructed readouts were evaluated on the specified documents; no second model was trained.

Reordering the BF16 rows in an independent native output tensor reproduces every prescribed SmolLM2 logit in the original pinned kernel for both permutations. The backbone consumes its original embeddings; modifying both copies of a tied tensor would define a different intervention. The two effective weight differences have rank 576, with relative Frobenius norms 0.74898 and 0.37368, respectively. Small index storage here coexists with a full-rank change of the effective readout. The minimum rank of any decision-reversing readout remains undetermined.

The four FP32 query rows belonging to any one of the 59 SmolLM2 articles separate all movable column vectors except the two pairs (5,9) and (7,45175). Those pairs agree throughout the 236-row template. Therefore the best action on the observed teacher is determined after one article. Opposite material choices under the original and permuted templates prove one article necessary. The experiment does not identify the training frequency of the constructed readout.

## Common assignment upper bound

For immutable teacher probabilities p, let d be the logit of the second candidate minus that of the first. Its candidate normalizer offset is constant under a teacher permutation. On the movable columns only, construct integer arrays x = round(2^40 p_hat) and y = round(2^18 d). The probabilities p_hat have certified error from the project's softmax implementation. The verifier checks exact binary64 differences for the original candidate logit contrasts. On a row, with x and y sorted in ascending order independently, set A_1 = 0 and A_{k+1}−A_k = (x_{k+1}−x_k)y_k. Set B_k = x_k y_k−A_k. Monotonicity gives A_i+B_j ≥ x_i y_j for every i,j, with equality on the increasing assignment. Reassociate the A prices with source IDs and the B prices with destination IDs. Sum the per-row prices over all rows to obtain A_i and B_j. Their total is the rowwise upper bound.

For the joint score C_{ij} = sum_r x_{ri} y_{rj}, retain destination prices. Any chosen source price can be reduced to max_j (C_{ij}−B_j). Feasibility for every source/destination pair is preserved. We selected the 8,192 largest source column masses and checked every possible destination for each. Each permutation uses each destination exactly once, so adding these prices still bounds every shared assignment. Subtracting the exact integer identity score bounds its gain over the true original gap, after adding a quantization allowance. This uses ordinary assignment duality. The upper certificate depends on the measured template and candidate contrasts.

For one row with m eligible columns, the absolute error of a permuted-minus-original contrast when replacing its p and d by x/s and y/t is at most 2 e max|d| + sum(x)/(s t), where e = m/(2s) + 2 rel + 2^(-52). Here the full-row mass approximation has total absolute error at most 2 rel, s = 2^40 and t = 2^18. The expression follows by applying the triangle inequality to the original and permuted dot products. Positive coordinates entering and leaving the movable set have not been assumed. The mean allowance is below 4.64e-7 nat/token.

The exact verifier splits each integer source entry into a multiple of 65,536 and a remainder. It checks that each resulting partial dot and each of its products or intermediate sums has absolute value below 2^53, so binary64 BLAS computes both integer dots exactly. It recombines them in int64 after checking the magnitude bound. Each source discount is saved in qwen-dual-donors.csv.gz. Fractions preserve the final quantization and aggregation allowance. A preliminary single-precision verifier gave the weaker upper bound −0.00011350044. A 45-degree rotation of consecutive pairs of rows did not improve the independent relaxation.

## Exact interpolation and physical precision

Let H have the actual effective hidden states in its rows, W their baseline real output matrix, and Z the desired logits. Set E = Z−HW. A real untied correction with H D = E exists exactly when H H† E = E. In that case D_0 = H† E minimizes its Frobenius norm, since every other solution is D_0 + N with HN = 0 and the columns of D_0 orthogonal to the kernel of H. Its rank equals rank(E), because H D_0 = E and D_0 = H† E. Thus the minimum rank and minimum norm are attained simultaneously. With an additive adapter after a native output operation, replace HW by that native output. An auditor without H cannot apply this check to unobserved contexts.

Modular elimination over 65,521 gives exact full row rank for the dyadic BF16 hidden matrices on EWT (192 × 576) and WikiText (236 × 576). Their measured extreme singular values are 4.40008, 452.60954, and 2.42698, 462.10536, respectively. On WikiText we separately targeted the maximizing independent row permutation for block26−block8. The required real correction has exact rank 236 and minimum Frobenius norm 1,042.20 versus 716.52 for the head. The real dot product of the original BF16 weights already differs from native FP32 by up to 0.000015721. The fitted binary64 products differ from target by at most 2.09e-13. The smallest distance from a target FP32 value to a rounding midpoint is 2^(-46), about 1.42e-14. 5 target coordinates have their nearest boundary within the measured maximum fit residual. Casting the fit to FP32 changes one of 11,599,872 output bit patterns. Rounding the fitted weights and executing the native BF16 kernel reproduces zero of 236 cache packets. This failure is specific to the engineered fit; it is not a global BF16 infeasibility proof.

For a finite-precision target ordinate, bit equality requires the computed result to lie in the rounding cell delimited by adjacent representable midpoints, with ties assigned by the specified rounding convention. An absolute error bound alone must be compared to each individual margin, including coordinates close to zero. A native dot product involves input conversion and intermediate rounding, and need not equal a single rounded real dot product. The empirical cache agreement for permuted head tensors avoids that inference.

## Reproduction and authorship

Run the following commands from the repository root. The compact command needs the checked-in files and NumPy. It sums rowwise outward ticks, verifies physical maps and the integer certificate data. The complete commands require the original local research assets. The hash-verified native model and original hidden rows are read from the archived ranking-research.zip. The Qwen inputs follow the existing market capture protocol. The native BF16 replay additionally needs the pinned b13032 Windows DLLs; the tested kernel was the Alder Lake path.

```powershell
python research/verification-cost/shared/replay.py
python research/verification-cost/shared/recover.py
python research/verification-cost/shared/shared_permutation.py smol
python research/verification-cost/shared/shared_permutation.py qwen
python research/verification-cost/shared/relaxation.py smol
python research/verification-cost/shared/relaxation.py qwen
python research/verification-cost/shared/sparse.py
python research/verification-cost/shared/native_permuted.py
python research/verification-cost/shared/interpolation.py
python research/verification-cost/shared/smol_signatures.py
python research/verification-cost/shared/open_direct.py
python research/verification-cost/shared/row_evidence.py smol
python research/verification-cost/shared/row_evidence.py qwen
python research/verification-cost/shared/dual_exact.py
```

The full scripts may use LOGIT_CAPTURE_BUILD for an external build-data directory, LOGIT_RANKING_ARCHIVE for the ranking-research.zip path, and LOGIT_SHARED_INPUTS for an existing private input directory. Default raw inputs are build/q35-market, build/native-ranking/llama-bin, and the local ranking archive. The recovered private inputs are written into the ignored inputs subdirectory. The per-row numeric enclosures, the small permutation arrays, the original model hash and the integer certificate can be checked without fitting models. Reproduction of scores from original logits needs the associated raw arrays.

The investigator proposed the common output permutation and ran both searches. The audit of shared-template column signatures and the analytic model distinction were carried out within the same research project. The exact assignment bounds, smaller map, native weight rewrite and interpolation control were post-protocol analyses. No external peer review or independently trained alternative model is claimed.
