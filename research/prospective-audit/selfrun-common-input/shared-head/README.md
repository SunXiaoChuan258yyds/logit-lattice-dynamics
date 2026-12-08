# Shared neural output heads on the frozen LFM2-350M trunk

A single context-independent rank-12 output adapter on the frozen teacher reproduces the six high-budget RFC pure files and changes the unique best physical candidate from ddd to dug in seven overlapping menus. A second adapter reproduces the same files and changes ugd to udg in the eighth menu. Each adapter runs on the same natural text and unchanged pretrained trunk as the source world. Each target panel, authentic risk and candidate menu was already known when the heads were fitted. This is a finite-panel realizability result. [Protocol before new forwards](PROTOCOL.md) · [All nine candidates and raw-output receipts](linear-results.json)

| Fitted target | Matching RFC documents | Source winner and lead | Adapted winner and lead | Matching off-fit documents |
|---|---:|---|---|---:|
| ddd–dug | 6/6 | ddd, 0.00609069 | dug, 0.00207649 | 0/6 |
| ugd–udg | 6/6 | ugd, 0.00732119 | udg, 0.00074444 | 0/6 |

Each lead is in nats per position over all three real candidates in its respective menus. For each head the other menu group preserves its source winner. The twelve emitted FP32 rows match the corresponding historical witness in every one of their 786,432 coordinates. The original writer re-emitted and compared all 786,792 bytes in the six documents. Identity of the logits and hashes of all nine measured GGUF candidate arrays bind the full risk intervals and the two-world randomized minimax lower bounds of 0.00154854 and 0.00067573 to these physical head executions. [Loss and game enclosures](../heldout-layout/real-menu-witness/verified.json)

## What runs on the model

The ordinary b13032 CPU forward produces raw output logits. Its embeddings API suppressed sparse logits on the first input. We instead recorded the actual FP32 `result_norm` operand through the GGML scheduler's inspection callback during an ordinary forward. Its shape was 24 by 1,024. The uninstrumented and instrumented logits match all 1,572,864 original FP32 values. Calling the actual GGML BF16 terminal projection on the captured states separately produced the same logits in every bit. The GGUF uses its tied BF16 input embedding for the base output projection. The residual output path is untied and runs as a NumPy layer after that native projection. It uses no extra input at prediction time. [Capture and native-kernel comparison](native_state.py) · [Shared inference layer](head.py)

Write the twelve RFC hidden vectors as the rows of a matrix H, their native logits as Z, and a designated alternative FP32 target as T. For the thin SVD H=UΣVᵀ the fitted residual matrix is B=VΣ⁻¹Uᵀ(T−Z). Every solution to HB=T−Z has the same projection on the row span of H, so this solution minimizes its Frobenius norm. The observed hidden matrix had condition number 2.9022. In a new model forward the head computed each output as FP32(z+(hV)D), where D=Σ⁻¹Uᵀ(T−Z). The two multiplications and residual addition used binary64. The SVD basis was computed from hidden states alone. Inference uses identical fixed matrices on every input and receives no row identifier, reference examples, paid-token mask or candidate outputs. The training procedure deliberately interpolates twelve fully observed examples with twelve independent hidden directions. [Fit](fit.py) · [Fresh forward with saved weights](execute.py)

Each factorization stores 798,720 parameters and takes 6,389,760 bytes in binary64. The two fitted residuals have Frobenius norms 313.16 and 314.21, compared with 194.82 for the native tied output matrix. On the fitted RFC positions the root-mean-square logit changes were 41.686 and 41.687, against a source RMS of 3.019. The corresponding mean total-variation distances between full next-token distributions were 0.00954 and 0.00966. The most likely token stayed the same at all twelve positions. On twelve positions in six other, previously collected Python documentation excerpts, each adapter changed nine most likely tokens, preserved zero pure files, and had mean total variation 0.762 or 0.805. These observations give no prevalence estimate for independently trained or released teachers. In particular, fixing the original tied output head in addition to the trunk specifies a narrower family. [Per-panel and per-file measurements](linear-results.json)

## Precision and rank

Both plain FP32 linear heads retained zero of six RFC files. The intended point winner changes survived, while the FP32 output differed from its target at 666,743 or 665,231 coordinates. The largest difference was 0.00003052. The registered FP32 gated extensions passed through the native logit wherever the computed residual had magnitude below 0.001. That preserved one or zero complete RFC files. The 513 allowed scalar shifts left three or five RFC rows with no matching pure record even when shifted independently. The fitting fallback therefore retained the zero shift for both. Independent enclosures on their actual output rows confirmed the directions of the point decisions. [FP32 extension protocol](FP32-PROTOCOL.md) · [Every shift and rejection count](gate-calibration.json) · [Emitted files and enclosed risks](gate-audit.json)

Truncating the learned operator to any tested positive rank below twelve (1, 2, 4, 6, 8, 9, 11) retained zero of the six pure files for either alternative. Point rankings often changed even for these nonmatching records. Rank zero retained all six files and every source winner. [Rank-by-rank files and decisions](ranks.json)

For the two specific target panels, twelve is also the smallest possible rank of a real linear residual evaluated before a final rounding to FP32. Select the twelve vocabulary columns recorded in the certificate. Let M be the resulting 12-by-12 matrix of target minus native logits. Its inverse was computed by exact rational elimination on the original binary32 numbers. An underlying real pre-round matrix giving these same rounded targets restricts to M+E on those columns. Every selected FP32 target has magnitude below 128, giving |Eᵢⱼ|≤2⁻¹⁸ under round-to-nearest. The verified bounds on ||M⁻¹E||∞ are 0.000002288 and 0.000001832. Thus M+E is invertible and the residual must have rank at least twelve. Other targets with equal pure bytes and opposite decisions may require lower rank. This exact-rank statement assumes real linear evaluation followed by final rounding. [Exact rational minor and original head norm](rank-check.json) · [Independent calculation](rank_check.py)

## Replay

For the compact receipt check run `python -I -B research/prospective-audit/selfrun-common-input/shared-head/check_receipts.py` from the repository root. It uses the standard library.

The original forward-study layout provides pinned b13032 CPU binaries, the BF16 teacher GGUF, the acquired candidate arrays, original documents and pure files. Run the following from the repository root in that layout. The saved factors are self-contained for inference on the specified trunk. The private raw run directory `../shared-head-raw` retains them, fresh logits and full emitted files. The compact receipts bind these artifacts and the reconstruction scripts regenerate them.

```powershell
$p = "research/prospective-audit/selfrun-common-input/shared-head"
$py = "../qeval-env/Scripts/python.exe"
& $py -B "$p/native_state.py"
& $py -B "$p/fit.py"
& $py -B "$p/execute.py"
& $py -B "$p/audit.py"
& $py -B "$p/gated.py" prepare
& $py -B "$p/gated.py" execute
& $py -B "$p/audit.py" --gated
& $py -B "$p/ranks.py"
& $py -B "$p/rank_check.py"
```

The prospective test of independent released competitors and the historical seven-menu and one-menu contrasts address separate populations. This experiment uses the historical real candidate outputs and reports how much context-sharing in the alternative teacher is compatible with their measured decisions.
