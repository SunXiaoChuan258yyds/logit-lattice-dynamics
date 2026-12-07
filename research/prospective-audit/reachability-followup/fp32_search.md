# A binary32 terminal projection with the complete archived qeval record

Two single-precision terminal inputs for the fixed SmolLM2-135M output head produce all 1,540 bytes of the archived LAMBADA-1790 record. The 128 retained raw logits also match the archived row exactly. Each input occupies 2,304 bytes in ordinary model coordinate order.

| Operand | KL to Bartowski | KL to mradermacher | Certified interval for the difference, nat | Squared post-RMS radius |
|---|---:|---:|---|---:|
| 0 | 0.07716844546 | 0.07072008760 | [0.006448357782, 0.006448357935] | 560.810475 |
| 1 | 0.07755905276 | 0.08103093126 | [−0.003471878582, −0.003471878429] | 564.778315 |

Both projections use PyTorch 2.6.0+cpu with one thread. The whole GGUF SHA-256 is `f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57`, and the embedded head tensor has SHA-256 `dbe321b43856cffd6920fc39ce1e9750556c3698aae47ca561652548d23dc2cd`. The physical head is widened exactly from its release FP16 weights to FP32. A fixed, calibrated feature layout orders the 576 columns by decreasing absolute activation in the archived `anchor.f32`, breaking ties by original index. Both inputs and the stored weights undergo this same permutation. Two contiguous binary32 `torch.mv` calls on blocks of 432 and 144 features produce two FP32 vectors, which are added in FP32. The archived qeval writer takes the FP32 log-softmax of that vector. Calibration uses the old teacher activation. The search uses double precision to design the input vectors. The verifier reads the two saved binary32 inputs and performs only the specified binary32 projection. The layout digest is `808b97d7db8151f0f588de3e52c8bfb7a6565c0eb227dabcc18230c0dfdeae44`. [Search and operands](fp32_search.calibrated.json) · [Independent replay and enclosures](fp32_search.verified.json)

The exploratory search first used the original column order, with 384 and 192 features. The finite search evaluated 245 full rows for each operand. Its closest rows matched all 128 raw logits at the archived indices, but the ordered top ID sets differed and zero probability words matched. The calibrated search took 26 and 24 full-row evaluations, stopping separately at the first complete collision with the required sign and radius below 576. Candidate-row KL values and the original archive were visible during the construction. This is a constructive terminal-head example for the two fixed candidate rows. Generation of these operands by discrete text and use of this arithmetic by the stock GGML runtime are separate questions. [Original-order search](fp32_search.native.json) · [Search implementation](fp32_search.py)

The independent verifier uses the SHA-bound candidate rows, implements the fixed permutation using NumPy stable sorting and replays both model operands in a fresh process. It compares both physical packets to the archived record byte for byte and applies the existing directed KL-difference enclosure to the emitted FP32 logits. [Verifier](fp32_search.verify.py)

```powershell
$d = "research/prospective-audit/reachability-followup"
& ../qeval-env/Scripts/python.exe -B "$d/fp32_search.verify.py"
```
