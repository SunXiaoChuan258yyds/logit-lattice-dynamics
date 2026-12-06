# Reproducing the Pythia-70m BF16 trajectory

The protocol fixed eight training states, four centering rules, document selection, five calibration forecasts and the +0.10 nat/target threshold. The numerical lock contains all 40 forecast values and the 32 calibration documents' row measurements. The independent validation split has 64 documents, with eight observed targets per document. Each row is scored at zero, the softmax-weighted mean, the maximum and the arithmetic mean of the clean logits. [Protocol commit](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/f6ab29f378006411728e8191671c20d4bcddd7ba) · [Numerical forecast commit](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/b52e6bb54a1183ad21831e006bd0be452109f8c7)

## Offline verification from an extracted archive

From the extracted repository root, use Python with NumPy. The verifier checks the SHA-256 of each compressed archive, document membership, row identities, point estimates, intervals, certificate counts, each forecast error and all threshold decisions. It groups the rows independently and applies bootstrap document multiplicities as matrix weights. The scoring command regenerates the JSON summary and the table for the paper.

~~~sh
python experiments/trajectory_verify.py
python experiments/trajectory_score.py --out rebuilt-trajectory.json --paper rebuilt-trajectory.tex
~~~

The gzip tables contain one line per document, token position, checkpoint and centering rule. The per-row SHA-256 identifies the clean full-vocabulary FP32 row. The signed hard-target change is cast cross-entropy minus clean cross-entropy. The KL is evaluated under the clean model distribution. Each document contributes equally to the reported mean. The same 4,000 document index draws are used across checkpoints and centers. Both calibration and validation manifests record the official model revisions and individual file digests, corpus digest, token-tensor digest, checkpoint row digests, software versions, computation times and weight transport. The raw text and target identities can be recovered from the pinned public corpus and tokenizer. [Calibration files](../../forecasts/trajectory) · [Validation manifest](manifest.json) · [Complete summary](summary.json)

## End-to-end FP32 forward replay

Use a Git checkout containing the two commits above, with Python, NumPy, PyTorch, Transformers, Safetensors, Requests and threadpoolctl. The archived run used Python 3.12, PyTorch 2.14.0, NumPy 2.5.5 and Transformers 4.48.3, with eager attention and CPU FP32 weights. Choose one absolute private cache directory accessible from both worktrees. In the commands below, substitute that directory for `/absolute/path/pythia-cache`.

1. Download the pinned-model sources and corpus using the official files. The optional `--compact` flag uses a smaller official serialization when available. It verifies that transfer's SHA before weights-only decoding, reconstructs the historical safetensors bytes under the official header and accepts only a match to the complete official safetensors digest. Model forwards always load the verified safetensors file.

   ~~~sh
   python experiments/trajectory_fetch.py --cache /absolute/path/pythia-cache
   ~~~

2. Run calibration in its own fresh worktree. This preserves the archived numeric lock and runtime manifest in the checkout used to score validation.

   ~~~sh
   git worktree add --detach ../trajectory-calibration HEAD
   cd ../trajectory-calibration
   python experiments/trajectory.py calibrate --cache /absolute/path/pythia-cache --protocol-lock f6ab29f378006411728e8191671c20d4bcddd7ba
   ~~~

3. Return to the original checkout containing the archived forecast files. From that checkout run the locked validation scoring and verify the reconstructed summaries.

   ~~~sh
   python experiments/trajectory.py score --cache /absolute/path/pythia-cache --protocol-lock f6ab29f378006411728e8191671c20d4bcddd7ba --forecast-lock b52e6bb54a1183ad21831e006bd0be452109f8c7
   python experiments/trajectory_score.py --out results/trajectory/summary.json --paper paper/trajectory-results.tex
   python experiments/trajectory_verify.py
   ~~~

The validation command checks all archived forecast bytes against the numerical commit. Replayed inference can differ across CPU libraries. Rows and input hashes identify the differing stage when comparing platforms. The offline reconstruction uses the published numerical rows and can run without network access, model weights or a GPU.

## Held-out thresholds and adjacent contrasts

On the eight sampled states, step 143,000 is the first point estimate above +0.10 nat/target and the first with its 95% lower endpoint above +0.10. Every earlier upper endpoint is below +0.10. The interval from step 96,000 to step 143,000 contains no sampled intermediate state. The exact-KL, labeled, Fisher and binade forecasts each selected step 143,000 before reveal. The zero forecast selected no crossing.

| Training step | Raw hard loss change | Pointwise 95% interval | Rows with U ≤ 0.002, raw / weighted / max / mean (each out of 512) |
|---:|---:|---:|---:|
| 0 | -0.000005 | [-0.000086, +0.000075] | 512 / 512 / 512 / 512 |
| 512 | +0.000605 | [-0.000460, +0.001666] | 512 / 512 / 512 / 509 |
| 4,000 | -0.000705 | [-0.001927, +0.000456] | 503 / 512 / 512 / 440 |
| 16,000 | -0.001716 | [-0.002819, -0.000645] | 500 / 512 / 512 / 441 |
| 32,000 | -0.000066 | [-0.001515, +0.001374] | 483 / 512 / 512 / 422 |
| 64,000 | -0.002440 | [-0.004773, -0.000116] | 20 / 512 / 512 / 414 |
| 96,000 | +0.032432 | [+0.007345, +0.057599] | 0 / 512 / 512 / 359 |
| 143,000 | +1.699724 | [+1.507278, +1.882343] | 0 / 512 / 512 / 70 |

| Adjacent training steps | Paired difference in raw hard loss change | Pointwise 95% interval | Bonferroni interval (seven contrasts) |
|---:|---:|---:|---:|
| 0 → 512 | +0.000610 | [-0.000435, +0.001678] | [-0.000830, +0.002019] |
| 512 → 4,000 | -0.001310 | [-0.002949, +0.000336] | [-0.003578, +0.000897] |
| 4,000 → 16,000 | -0.001011 | [-0.002716, +0.000666] | [-0.003383, +0.001280] |
| 16,000 → 32,000 | +0.001650 | [-0.000256, +0.003618] | [-0.001156, +0.004366] |
| 32,000 → 64,000 | -0.002374 | [-0.004661, -0.000009] | [-0.005480, +0.000787] |
| 64,000 → 96,000 | +0.034872 | [+0.009145, +0.060676] | [-0.000410, +0.070341] |
| 96,000 → 143,000 | +1.667292 | [+1.473069, +1.853587] | [+1.406340, +1.917432] |

Three adjacent point estimates decrease. The pointwise interval for 32,000 to 64,000 lies below zero. All three decreases have Bonferroni intervals containing zero. The final increase is the only adjacent change whose adjusted interval excludes zero.

Mean absolute errors against the eight held-out raw hard-loss means are 0.21721 for zero, 0.01272 for calibration self-KL, 0.01759 for the labeled calibration mean, 0.06010 for the known-error Fisher approximation and 0.07018 for binade spacing. At step 143,000 those forecasts were 0, 1.60705, 1.82783, 2.17109 and 2.25180 nat/target.

All 16,384 validation row/center pairs satisfy measured self-KL ≤ U. At the endpoint the mean self-KL values are 1.67221946, 0.00000948, 0.00002177 and 0.00043435 for raw, weighted, max and mean. The corresponding mean bounds are 583.25137, 0.00005779, 0.00012343 and 0.00287109. These bounds apply to the clean-to-cast KL. The JSON summary gives the mean bounds and both hard-loss and KL intervals for every state and center.
