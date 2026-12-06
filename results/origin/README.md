# Folded native output heads

## Held-out results

The calibration forecast called both incremental claims negative. On the whole-document paired bootstrap, zero of the six required baseline-versus-learned comparisons cleared 0.002 nats per token with a positive lower interval endpoint. A separate bootstrap implementation recovered 186 held-out values from the token files; its maximum discrepancy was 3.55e−15.

| Checkpoint | Head | Natural-reference excess CE | Forward KL | Origin RMS |
|---|---|---:|---:|---:|
| Pythia-70m | Unchanged | 1.639150 | 1.603930 | 1072.67 |
| | Mean | −0.000138 | 0.000613 | 18.32 |
| | Tuned alpha | 0.000369 | 0.000243 | 3.42 |
| | Mean and constant intercept | −0.000147 | 0.000262 | 3.36 |
| | Learned eight-component affine shift | 0.000225 | 0.000279 | 3.10 |
| | Oracle clean weighted mean then terminal cast | 0.000116 | 0.000010 | 0 |
| | Oracle clean maximum then terminal cast | 0.000399 | 0.000023 | 2.89 |
| DistilGPT2 | Unchanged | 0.003991 | 0.003923 | 52.17 |
| | Mean | 0.000441 | 0.000157 | 14.51 |
| | Tuned alpha | 0.000160 | 0.000062 | 9.13 |
| | Mean and constant intercept | −0.000091 | 0.000025 | 4.45 |
| | Learned eight-component affine shift | −0.000296 | 0.000155 | 2.80 |
| | Oracle clean weighted mean then terminal cast | 0.000028 | 0.000009 | 0 |
| | Oracle clean maximum then terminal cast | 0.000251 | 0.000020 | 2.67 |

The learned shift beat the unmodified head by 1.638925 [1.548025,1.729754] at 70m and 0.004287 [0.000161,0.008360] at DistilGPT2. Relative to the clean reference, the latter's unchanged BF16 head excess was 0.003991 [−0.000117,0.008026]. The other three deployable comparisons failed at both checkpoints. Their paired intervals, all method means and marginal intervals, and both clean references are in summary.json. Mean-centering's signed CE effect varied slightly around zero across held-out panels. Neither isolated snapshot estimates temporal instability.

Calibration fitted 512 and 768 coordinates through eight principal directions and one intercept on 1,024 positions per model. Calibration took 48.4 and 43.5 seconds. Scoring 2,048 target positions per checkpoint took 8.2 and 8.9 seconds (peak allocated GPU storage 2.59 and 2.64 GB for 70m and DistilGPT2). Every folded FP32 head agreed with the natural FP32 reference within the prespecified 0.002-nat gauge tolerance. The maximum per-target discrepancy was 0.000336 across both models. Padding the unmodified BF16 projection did not change its outputs as measured by NLL/KL.

## Reproduction

The calibration and test commands use CUDA BF16, PyTorch, Transformers, NumPy and the pinned corpus/model snapshots. PYTHIA70 and DISTILGPT2 denote local Hugging Face snapshot directories; CORPORA is a cache directory. Keep the files under results/checkpoint/ and results/gemm/ available for excluding all previously scored 20 Newsgroups document bodies.

```sh
python experiments/origin_head.py calibrate --lock 3f346fcbde6689236466d0cd1b032f63f4a10228 --pythia PYTHIA70 --distil DISTILGPT2 --cache CORPORA
python experiments/origin_head.py score --lock f2566b53a7e4c46e7bd52265084215ac77a519fb --pythia PYTHIA70 --distil DISTILGPT2 --cache CORPORA
python experiments/origin_score.py --input results/origin --output rebuilt-origin.json
python experiments/origin_check.py --input results/origin
```

The calibration JSONs include the entire grid of alpha values, the calibration forward KL and origin approximation RMS, the selected scalar and intercept, and the deployed FP32 vector. Every deployable head uses a single full-vocabulary BF16 matrix multiplication on the real normalized hidden states. Appending one intercept feature and fifteen zero features lets the common intercept enter before BF16 output rounding, with identical matrix dimensions for every folded control. For DistilGPT2 the unmodified input embedding remains tied to the frozen model while a separate buffer holds each transformed output matrix. The two oracle scores require the clean FP32 logits for each new row.

For the oracle paths the scalar subtraction uses float64 and the result is stored in FP32 before casting to BF16. The raw test files contain document hashes, token positions, losses, forward KL, squared origin errors, and numerical FP32 gauge deviations. The independent sampling unit is the whole document. Neither checkpoint tensors, token IDs nor source documents are redistributed.
