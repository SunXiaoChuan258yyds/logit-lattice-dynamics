# Native output multiplication

The registered natural checkpoint contrast passed on 128 new 20 Newsgroups documents. Pythia-14m met the ±0.002-nat equivalence criterion (−0.000263, 95% paired document interval [−0.001108,0.000539]). Pythia-70m incurred +1.608644 [1.522827,1.692725] nats per token. These effects describe applying low precision to the output projection with FP32 features fixed. They do not identify a training event. Both safetensors store linear head weights in FP16 (no additive bias); roughly one eighth of the values are exactly representable in BF16.

## Registered checks

| Condition | Pythia-14m | Pythia-70m |
|---|---:|---:|
| Natural native forward KL | 0.000168 | 1.624902 |
| FP32 product, BF16 output cast: signed CE excess | −0.000143 | 1.600494 |
| BF16 operands with FP32 product: signed CE excess | 0.000475 | 0.003899 |
| Further BF16 cast of that product: paired CE increment | −0.000736 | 1.605075 |
| Native product minus the cast of the rounded-operand FP32 product | −0.000002 | −0.000330 |
| Native product minus cast-only | −0.000120 | 0.008151 |
| Native, original weights minus vocabulary row mean: signed CE excess | 0.000397 | 0.001382 |
| Subtract natural logit mean before final cast: signed CE excess | −0.000290 | 0.001394 |
| Subtract natural logit max before final cast: signed CE excess | 0.000151 | 0.000147 |
| Zero-padded native head: signed CE excess | −0.000263 | 1.608644 |
| Native +512 inside padded projection: signed CE excess | 0.504363 | 1.612686 |
| Centered native +512 projection: signed CE excess | 0.000357 | 0.001366 |
| Mean natural common logit / median spacing at row mean | −0.3112 / 0.00390625 | 1054.97 / 8 |
| Mean max-minus-min logit span | 29.29 | 847.82 |

The improvement under 70m weight centering cleared the margin (+1.607262 [1.521247,1.691080]). The centered 70m native excess [−0.000088,0.002848] missed equivalence. The combined attribution gate failed. The 70m native-minus-cast difference [+0.008151, interval −0.027066 to +0.041799] also missed equivalence. The 14m stress and rescue gate passed, with a +0.504005 [0.455404,0.552132] paired improvement. All transformed FP32 gauge and ordinary-head checks met the 0.002 per-token tolerance; the largest discrepancy was 0.000709. Complete per-condition document intervals, including forward KL, are in summary.json. The two snapshots and conditional CIs supply no inference across model families.

The protocol's Stollenwerk et al. citation refers to *Output Embedding Centering for Stable LLM Pretraining*, arXiv:2601.02031, §2.3 Proposition 5. The directly relevant post-training quantization paper is Kadav et al., *Softmax Reparameterization for Output-Head Quantization*, arXiv:2609.31291. These are separate prior results.

## Reproduction

After installing PyTorch with native CUDA BF16 support, Transformers, safetensors, and NumPy, run from the project root. MODEL14, MODEL70 and CORPORA below denote local directories containing the pinned model snapshots and the verified 20news-bydate archive, respectively. The corpus loader can download the archive when the cache is empty.

```sh
python experiments/gemm_measure.py --small MODEL14 --large MODEL70 --cache CORPORA --lock 50e01690593312c861941f98a574d4a2342d589e
python experiments/gemm_trace.py --small MODEL14 --large MODEL70 --cache CORPORA
python experiments/gemm_score.py --input results/gemm --out rebuilt-gemm.json
python experiments/gemm_check.py --input results/gemm
```

The two measured runs took 37.6 and 27.5 seconds including model loads, evaluation and serialization, with 0.49 and 1.77 GB peak allocated GPU storage. The trace of each actual natural projection identified the same CUTLASS WMMA BF16 tensor operation, with BF16 inputs/output, in the aten::mm call. The two compressed files contain 20,480 token-by-setting records in total. An independent recount with integer document multiplicities reconstructed 414 means and interval endpoints with maximum absolute error 4.44e−16. Neither model tensors nor source text are included.
