# When a language model learns to predict better and its rounded token loss rises

**A randomized language-model head can improve the probabilities a user would obtain by averaging predictions while making a single evaluation more expensive.** We give an exact rank-dependent training law for a shared random output grid, a separate threshold for the first change in held-out token loss, and tests of where these predictions break. In a full small Transformer, independent rounding phases also produced opposite slopes. At ordinary output precision, a native BF16 cast on Pythia-14m fell below the registered materiality threshold.

[Read the paper (PDF)](paper/main.pdf) · [LaTeX source](paper/main.tex) · [一页中文说明 (PDF)](paper/decision-zh.pdf) · [四篇原文及阅读位置](docs/READING.md) · [Offline review guide](REVIEW_ISSUES.md)

The [downloadable ZIP](https://raw.githubusercontent.com/SunXiaoChuan258yyds/logit-lattice-dynamics/refs/heads/codex/logit-lattice-dynamics/review-package.zip) contains the paper, forecasts, raw measurements, and reproduction code. If you have already extracted it, open the review guide above and run `python reproduce.py` from this directory.

![Losses under fine and coarse rounding, rank-dependent response, and the held-out Reuters threshold](figures/main.png)

With one uniform random threshold per token's row of logits and identity straight-through differentiation, the expected update uses the **mean** predicted probabilities. Once a grid spacing covers the equilibrium span, the relaxation time of adjacent probability rank $j$ is approximately $h(j+K/(e^h-1))/\eta$. The spacing at which that single-cell solution applies is $h\ge\log(\pi_{\max}/\pi_{\min})$. The separate sign threshold predicts whether a helpful first update increases token cross-entropy after rounding. These results require explicit assumptions on the backward pass, quantizer and target support. [Theorems, proofs and counterexamples](docs/THEORY.md) · [Independent mathematical audit](docs/REFEREE.md)

| Evidence | Result | Scope |
|---|---|---|
| All 729 learned bigram logits, four prediction horizons | Compared with a single-speed oracle optimized on the observed trajectories, gap forecast MAE fell by 82.2% on Brown and 81.9% on reviews. | Each training row has its own parameters, 8 phase streams per corpus. |
| Reuters word LM: one update after a tied output | Calibration predicted a sign crossover at spacing 9.283. Held-out draw loss changed by −0.1034 at 6.962 and +0.0704 at 11.603 nat/word. | 160 official test documents, 6 initializations. The single-cell assumption failed for some rows at width 1. |
| Two-layer causal Transformer, all parameters trained | On Brown, steps 0→32 at width 12 changed single-draw loss by +0.7054 [0.6298, 0.7814], mean-probability loss by −0.4905 [−0.5097, −0.4712] nat/character. On reviews the changes were +0.7419 and −0.4773. | The domains share training trajectories. The sign split also occurs with independent phases. Fine rounding and float training improved both losses. |
| Frozen public Pythia-14m | Terminal BF16 cast on unshifted logits gave −0.00039 and −0.00049 nat/target in inaugural addresses and 20 Newsgroups; both document intervals fit within ±0.002. The width-32 fallback forecast failed. | Fixed checkpoint, 64 documents, 1,024 original targets. Output casting here excludes head GEMM and backward arithmetic. |

The main comparison concerns expected log loss of individual randomized predictions versus log loss after averaging probabilities. The former measures the cost if the deployed system draws once. The latter describes a prediction ensemble. A training team can distinguish a deteriorating single-draw readout from a deterioration of mean token probabilities by logging both on matched rows and remeasuring clean logits. The experiment does not support assigning ordinary BF16 training spikes to the modeled phase law.

## Reproduce

From the root of a checkout, with Python 3.10 or newer:

~~~sh
python -m pip install -r requirements.txt
python reproduce.py
~~~

The second command reconstructs the numerical tables and figure from released raw evidence on CPU. It does not require model weights, network access, or GPU training. The training run, full public-checkpoint replay, data access and PDF build instructions are separate. [Data, versions and heavy commands](docs/DATA.md) · [Main figure data](figures/main-data.csv) · [Full Transformer comparison](experiments/TRANSFORMER_RESULTS.md)

## What was frozen before each experiment?

| Evidence | Protocol or numerical lock |
|---|---|
| Character-table protocol and training-only numerical forecasts | [protocol](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/612600fba349e889e45d4f45977dc6fd01d6749d) · [forecasts](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/bbfdbba63b1f14210af55909d19777aea27f79cf) |
| Transformer predictions, controls and scoring | [registered protocol](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/043aa632b4f6ad04d7f628d43ed45bd8c8f3fbb4) |
| Reuters independent text/model | [protocol](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/557101ff99dc3c4ecc4749027f1b6ff44239b8cd) · [numerical crossover and eight-width curves](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/6ef879d598e475b59df70119c727dbad92e10d55) |
| Pythia forward-only experiment | [protocol](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/557101ff99dc3c4ecc4749027f1b6ff44239b8cd) · [forecasts conditional on clean logits](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/90e6238a2e93b93b9a1592ee3595040c4ed96f4e) |

[Candidate elimination](docs/SELECTION.md) · [Prior-art comparison](docs/PRIOR_ART.md) · [Review issues and preserved failures](REVIEW_ISSUES.md) · [License](LICENSE). Research draft for discussion; no submission or authorship is registered.
