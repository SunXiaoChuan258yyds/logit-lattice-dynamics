# What does output rounding cost a language model?

**A change of logit origin leaves softmax unchanged in exact arithmetic, but can move native BF16 token loss by more than a nat.** Under componentwise relative error we prove the sharp leading worst-case forward KL after optimal centering. In randomized heads, we recover joint threshold probabilities from scalar loss contrasts and show why lower-order probes cannot identify unrestricted higher-order dependence.

[English paper (PDF)](paper/main.pdf) · [One-page Chinese brief (PDF)](paper/decision-zh.pdf) · [研究结论与预测记录](docs/CONFERENCE_RESULTS.md) · [Reproducible source](paper/main.tex) · [Research skill](skills/ml-theory-paper/SKILL.md)

| Held-out comparison | Outcome | Decision |
|---|---|---|
| Native BF16 final projection versus FP32 | Pythia-70m +1.60864 [1.52283, 1.69273] nats/target on 128 held-out documents. Pythia-14m −0.00026 [−0.00111, 0.00054]. | Independent replication of a known checkpoint failure. Ordinary centering recovers 1.60726 nats at 70m. Its residual interval extends beyond ±0.002. |
| Eight saved Pythia-70m checkpoints | Terminal BF16 excess +0.0324 [0.0073, 0.0576] at 96k steps and +1.6997 [1.5073, 1.8823] at 143k. | The final checkpoint is the first sampled state past +0.10. A finite centered KL bound clears 0.002 on all 4,096 rows for both the weighted and maximum origins. |
| Learned affine origin versus three simple centered heads | The fitted origin reduces held-out RMS on both Pythia-70m and DistilGPT2. None of six comparisons clears the registered 0.002-nat criterion. | Retain the simple head in this comparison. A theoretically optimal origin for the error box need not optimize native hard-target loss. |
| Average-loss probes of five controlled rounding layouts | 140/140 pair decisions correct. Forecast gains over a size-informed comparator are 0.00393 [0.00293, 0.00508] and 0.00844 [0.00623, 0.01077] nat/target. | Only 70m clears the 0.005-nat practical gate. Unrestricted higher-order interactions require additional probes. |
| Training with shared features | The full response reduces held-out perturbation forecast RMSE by 86.8–93.6% against a factorized response. | Tested on frozen features with 63 trainable readout parameters. Reintegration of the nonlinear mean field is still more accurate. |

The manuscript also follows terminal BF16 sensitivity at eight checkpoints from one public Pythia-70m pretraining run and separates fixed-row arithmetic from a change of the training dynamics. Paired document intervals condition on the specified checkpoints. [Longitudinal forecasts](forecasts/trajectory) · [Native GEMM measurements](results/gemm/README.md) · [Cross-family origin intervention](results/origin/README.md) · [Nearest published comparisons](docs/CONFERENCE_REVIEW.md)

![Fixed-checkpoint loss and held-out forecast accuracy](figures/conference.png)

## Reproduce

From the root of an extracted review archive or a Git checkout, use Python 3.10 or newer with NumPy and Matplotlib.

~~~sh
python -m pip install -r requirements.txt
python reproduce.py
~~~

The second command reconstructs the checkpoint trajectory table and both figures, verifies the main forecast experiments, and checks the new native comparisons against archived token measurements on CPU. No network, model downloads or GPU are needed for this stage. Per-token model extraction and new training runs have separate dependencies. [Exact heavy commands](docs/DATA.md) · [New figure source](figures/conference-data.csv) · [Review and limitations](REVIEW_ISSUES.md)

The reusable skill lives at `skills/ml-theory-paper/`. Copy that directory into your Codex skills folder and invoke `$ml-theory-paper` when you want to select a research question, review a proof or prepare a reproducible paper. The installed skill lets the user choose which stage to run.

The [offline ZIP](https://raw.githubusercontent.com/SunXiaoChuan258yyds/logit-lattice-dynamics/refs/heads/codex/logit-lattice-conference/review-package.zip) includes the papers, code, forecasts, scores and reusable skill. The source commit and SHA-256 receipt are recorded in the repository. [Release receipt](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/blob/codex/logit-lattice-conference/docs/RELEASE.md)

## Earlier training experiments and their public locks

The conference revision's five additional protocols and numerical locks are listed in the [evidence register](docs/CONFERENCE_RESULTS.md).

| Evidence | Protocol or numerical lock |
|---|---|
| Character-table protocol and training-only numerical forecasts | [protocol](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/612600fba349e889e45d4f45977dc6fd01d6749d) · [forecasts](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/bbfdbba63b1f14210af55909d19777aea27f79cf) |
| Transformer predictions, controls and scoring | [registered protocol](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/043aa632b4f6ad04d7f628d43ed45bd8c8f3fbb4) |
| Reuters independent text/model | [protocol](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/557101ff99dc3c4ecc4749027f1b6ff44239b8cd) · [numerical crossover and eight-width curves](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/6ef879d598e475b59df70119c727dbad92e10d55) |
| Pythia forward-only experiment | [protocol](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/557101ff99dc3c4ecc4749027f1b6ff44239b8cd) · [forecasts conditional on clean logits](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/90e6238a2e93b93b9a1592ee3595040c4ed96f4e) |

[Candidate elimination](docs/SELECTION.md) · [Prior-art comparison](docs/PRIOR_ART.md) · [Review issues and preserved failures](REVIEW_ISSUES.md) · [License](LICENSE). Research draft for discussion; no submission or authorship is registered.
