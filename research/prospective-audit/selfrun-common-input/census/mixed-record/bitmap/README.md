# What it costs to name the retained tokens

Two layouts can store the same kind of numerical information at different prices. The frozen mixed writer and its sparse comparator each spend eight bytes per retained token ID. A membership bit per vocabulary entry, followed by binary32 head values in token-ID order, lets the reader recover the set and the corresponding log probabilities exactly. The decoder sorts the observations by log probability and groups ties deterministically. Both new formats completely exhaust the original high byte budget in every document. They use identical row frames and share the same pinned log-softmax producer with the original top-k records. The formats decide how many tokens to retain before seeing the candidate files.

At the prespecified threshold the conditional sparse control rose from 431 to 462 of 468 legal menus. Mixed rose from 451 to 462; the sets of certified menus now coincide. With only the offset assumption, pure certified 460 and mixed 455. The five losses all occurred on Smol. Under either contract, the computed pure bitmap threshold was no greater than the bitmap mixed threshold on every individual controlled menu, throughout the entire tolerance range. This statement compares these implemented upper bounds on this catalogue. It gives no model-wide ordering of the two physical information sets. Both bitmap readers certified all four natural full panels and all 48 already known family/document comparisons. The old pure readers missed one full panel and at least one document. The registered strict Smol advantage of mixing **failed**. The predicted improvement of pure on Smol and preservation of the 125 Qwen releases held.

| Scope and contract | Menus | Original sparse | Original mixed | Bitmap sparse | Bitmap mixed | Mixed gains | Mixed losses | Smaller mixed threshold | Equal | Larger |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| smol135 / offset | 343 | 209 | 328 | 335 | 330 | 0 | 5 | 0 | 330 | 13 |
| smol135 / avx2 | 343 | 306 | 330 | 337 | 337 | 0 | 0 | 0 | 337 | 6 |
| qwen05 / offset | 125 | 121 | 109 | 125 | 125 | 0 | 0 | 0 | 125 | 0 |
| qwen05 / avx2 | 125 | 125 | 121 | 125 | 125 | 0 | 0 | 0 | 125 | 0 |
| natural all / offset | 4 | 3 | 3 | 4 | 4 | 0 | 0 | 0 | 4 | 0 |
| natural all / avx2 | 4 | 3 | 3 | 4 | 4 | 0 | 0 | 0 | 4 | 0 |
| natural documents / offset | 48 | 42 | 48 | 48 | 48 | 0 | 0 | 0 | 48 | 0 |
| natural documents / avx2 | 48 | 47 | 48 | 48 | 48 | 0 | 0 | 0 | 48 | 0 |

## Fixed-length support coding

Suppose the numerical field reserves exactly 32 bits for each of K retained values, the identities are drawn from every K-subset of the known V-word vocabulary, and the support field has fixed width. Distinct supports with the same retained values must have distinct support codes. The field therefore needs at least ceil(log2(binomial(V,K))) bits. A lexicographic rank of the K-subset meets this requirement; the numerical field can list values in increasing token-ID order. For B available bits after any fixed native fields and residual, the largest possible K in this separated layout is the largest integer satisfying 32K+ceil(log2(binomial(V,K))) <= B. This prices lossless support representation under explicit field constraints. Variable-length records, prediction-dependent codebooks and quantized numerical values use different constraints.

| Vocabulary | Record | Original K | Bitmap K | Maximum K under separated fields |
|---|---|---:|---:|---:|
| 49,152 | Pure | 4,096 | 10,753 | 11,105 |
| 49,152 | Mixed | 2,048 | 4,608 | 5,378 |
| 151,936 | Pure | 12,661 | 33,237 | 34,325 |
| 151,936 | Mixed | 6,330 | 14,244 | 16,626 |

At the two vocabulary sizes, the pure bitmap stores 96.83% of the greatest possible number of binary32 entries under those restrictions. The mixed bitmap stores about 85.7%. The counting bound certifies head capacity only. It does not predict decision coverage for the enumerative encoding.

## Inputs, outputs and replay

The registration is Git 2e0dbea4d4cf067a512b168d37f8ce27e93e11e6. The teacher and candidate logits are the original, previously opened captures. This design is a preregistered change in representation on known panels, with no new independent candidate-release events. Re-encoding uses the actual pinned PyTorch writer and saves all physical bitmap files under the external capture directory. The reader reloads those bytes, checks support and binary32-value equality by token ID, byte budgets, row and candidate identities, then validates each comparative interval against archived outward dense evidence. On the controlled sets that is 24 rows times 147 or 75 candidate pairs per format and contract, plus 24 rows times three pairs for each natural panel. Six JSON files retain packet hashes, named menus, pair bounds, individual thresholds and the smallest row-level enclosure margins.

From this directory, `python -I -S -B replay.py` rebuilds the table from six small files and the frozen comparison records. `python -I -S -B support_capacity.py` checks the four capacity boundaries using integer binomial coefficients. To regenerate from the original captures from a repository checkout adjacent to the original external inputs, run the following in PowerShell.

```powershell
$study='research/prospective-audit/selfrun-common-input/census/mixed-record/bitmap'
foreach ($panel in 'census','panel1','panel2') {
  foreach ($family in 'smol135','qwen05') {
    & ../qeval-env/Scripts/python.exe -B "$study/run.py" ../selfrun-common-input $panel $family --packets "../selfrun-common-input/bitmap-control/$panel/$family" --out "$study/$panel-$family.json"
    if ($LASTEXITCODE) { throw "Bitmap run failed" }
  }
}
```
