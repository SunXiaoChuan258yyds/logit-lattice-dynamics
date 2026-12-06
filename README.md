# 稀疏教师缓存能否选对量化模型？

在 SmolLM2-135M 上分别只量化一个 Transformer 块，30 个候选文件的大小完全一致。按完整教师分布计算，WikiText 测试集上第 26 层最适合量化。公开评分规则的默认设置 K=32,768 也选中第 26 层，435 对比较中有 4 对次序相反，差距均低于预设的 0.0001 nat/token。将缓存缩到 K=512 后，评分选中了真实排名第 21 的第 8 层，平均 KL 多出 0.00011353 nat/token。[中文结果与复算入口](docs/RANKING_RESULTS.md) · [英文论文](paper/main.pdf) · [中文摘要](paper/decision-zh.pdf)

两次预注册分别检验整网候选排序和等字节选层。文中保留未达到的预测、同权限下直接重放教师输出层的对照，以及头部舍入和尾部均匀化的探索性分解。[整网协议](docs/RANKING_PROTOCOL.md) · [等字节选层协议](docs/LAYER_SELECTION_PROTOCOL.md) · [原始测量](results/layer-selection/measurements.csv) · [版本与资料](docs/RELEASE.md)

本轮作者侧独立评审给出 **4/6（弱接收），可信度 4/5**。评审认为现有证据支持讨论压缩评分的可靠性，尚不足以给出强接收判断。这是本地研究评估。[完整评审报告](docs/RANKING_REFEREE.md)

## 此前的缓存编码与部分读取研究

下文保留原有研究记录。此前论文、摘要及其当时的完整材料可在固定版本阅读。[上一轮交付快照](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/tree/05f3b7dcaf3cb1625ee1122ded24ff5800df4055)

### Optimal Encoding and Partial Readback of Logit Caches

**When does reading two blocks of a rounded logit cache determine whether its realized forward KL exceeds 0.01 nat?** The answer depends on what the reader knows about the writer. With a shared threshold the sharp individual-query count is determined by the number of consecutive verdict runs. With arbitrary adjacent outputs even an adaptive reader can need more than half the blocks on exactly the same packet.

[English manuscript](paper/main.pdf) · [中文一页摘要](paper/decision-zh.pdf) · [Evidence and failed predictions](docs/CACHE_RESULTS.md) · [Final independent assessment](docs/FINAL_CACHE_REVIEW.md) · [Release and verification](docs/RELEASE.md) · [Reusable research skill](skills/ml-theory-paper/SKILL.md)

The deployment appendix checks published writer implementations and adds an equal-total-byte sparse comparison. At 4,096 bytes per row ordinary top-k with a uniform tail had the lowest mean teacher-to-cache KL at all three checkpoints. The registered cross-corpus prior forecast failed at all three. [Packets, data and reproduction](results/sparse-tail/README.md) · [Writer implementations](docs/WRITER_IMPLEMENTATIONS.md) · [Phase-free randomized audit](docs/PHASE_FREE_AUDIT.md) · [Updated assessment](docs/DEPLOYMENT_EDITORIAL_REVIEW.md)

Across three checkpoints the known-phase procedure resolved 98.2–99.2% of realizations within two reads. On a separately locked Federalist test, the downstream reader classified all 1,152 realized packets using only a reference index of at most seven bytes and at most two physical blocks, with no clean logits or scales supplied at read time. A matched-codebook optimum exists, but on AG News the best adjacent U4 packet lowered mean KL over nearest rounding by only 2.2–3.4%. On the full-codebook control, matched-byte sparse FP16 was more accurate at all three checkpoints. These tests concern the fidelity of teacher distributions and the information needed to audit a packet.

~~~sh
python -m pip install -r requirements.txt
python reproduce.py
~~~

This recomputes the cache results and the preceding studies on CPU from the released row records. The full private handoff adds reference logits, packed realizations, earlier checkpoints and the original inputs available for redistribution. See each panel's readme for the model and packet regeneration commands.

## Earlier paper and retained experiments

**Finite-Precision Risk and the Limits of Predicting Token Loss.** Given a clean logit vector and a numerical error model, how much can changing its origin reduce worst-case distortion? Given two actual output heads and no targets, which loss comparisons carry over to the next tokens? The first question admits computable bounds. The answer to the second depends on how much the target law can differ from the reference law.

[English paper](paper/main.pdf) · [一页中文摘要](paper/decision-zh.pdf) · [结果与预测](docs/CONFERENCE_RESULTS.md) · [独立复审与投稿判断](docs/SECOND_REFEREE.md) · [全部材料移交指南](docs/HANDOFF.md)

| Evidence | Result | Scope |
|---|---|---|
| Finite-precision minimax origin | A sort and scan bracket fixed-origin risk with a sharp rounding gap of at most ½(pⱼtⱼ)². A second algorithm brackets the global optimum to prescribed additive tolerance. | Componentwise relative/additive logit errors and forward KL. [Proof and sharp examples](paper/finite-center.tex) |
| 384 full-vocabulary rows from 48 EWT documents per checkpoint | The widest global relative bracket was below 0.233%. On every row, at most 2.02 × 10⁻⁷ nat of worst-case KL could be gained over the clean probability-weighted center. | Pythia-14m and 70m, retrospective. The panel uses binary64. The smallest counted separation was checked with outward-rounded arithmetic. [Row data](results/finite-center/rows.csv.gz) |
| Native BF16/FP16 budget forecasts before opening target losses | 9/9 calls each at OPT-125m and Pythia-1B for the 0.002 nat/target budget. Three simple comparators made the same calls. Seventeen of eighteen document intervals lay wholly on the predicted side. | Four ordinary operations and five imposed offsets. Across the six ordinary pairs per checkpoint, KL ordered 2/6 and 5/6 correctly. Eleven of twelve paired intervals included zero. [OPT](results/transfer/README.md) · [Pythia](results/transfer-1b/README.md) |
| Sensitivity to unknown labels | At 70m and the raw origin, an adversary needs 43.55% uniform or 35.38% selectively allocated replacement to reach the budget. At the weighted origin about 0.10% targeted replacement suffices. | Exact extremal laws for a chosen neighborhood, measured on the fixed EWT rows. [Proof](paper/decision-proof.tex) · [Sensitivity data](results/decision-radius/summary.json) |

![Native-head held-out measurements with document intervals](figures/decision.png)

## Supporting studies

| Comparison | Outcome | Interpretation |
|---|---|---|
| Native BF16 final projection versus FP32 | Pythia-70m +1.60864 [1.52283, 1.69273] nats/target on 128 held-out documents. Pythia-14m −0.00026 [−0.00111, 0.00054]. | Independent replication of a known checkpoint failure. Ordinary centering recovers 1.60726 nats at 70m. Its residual interval extends beyond ±0.002. |
| Eight saved Pythia-70m checkpoints | Terminal BF16 excess +0.0324 [0.0073, 0.0576] at 96k steps and +1.6997 [1.5073, 1.8823] at 143k. | The final checkpoint is the first sampled state past +0.10. A finite centered KL bound clears 0.002 on all 4,096 rows for both the weighted and maximum origins. |
| Learned affine origin versus three simple centered heads | The fitted origin reduces held-out RMS on both Pythia-70m and DistilGPT2. None of six comparisons clears the registered 0.002-nat criterion. | Retain the simple head in this comparison. A theoretically optimal origin for the error box need not optimize native hard-target loss. |
| Average-loss probes of five controlled rounding layouts | 140/140 pair decisions correct. Forecast gains over a size-informed comparator are 0.00393 [0.00293, 0.00508] and 0.00844 [0.00623, 0.01077] nat/target. | Only 70m clears the 0.005-nat practical gate. Unrestricted higher-order interactions require additional probes. |
| Training with shared features | The full response reduces held-out perturbation forecast RMSE by 86.8–93.6% against a factorized response. | Tested on frozen features with 63 trainable readout parameters. Reintegration of the nonlinear mean field is still more accurate. |

## Reproduce the results

Run from a clean checkout or extracted project, using Python 3.10+ with NumPy and Matplotlib.

~~~sh
python -m pip install -r requirements.txt
python reproduce.py
~~~

The second command rebuilds the tables and three figures on CPU from the archived measurements. It also scores both sealed transfer forecasts. To rerun model inference, see the individual experiment protocols and GPU commands. [Data and commands](docs/DATA.md) · [Downloadable review archive](https://raw.githubusercontent.com/SunXiaoChuan258yyds/logit-lattice-dynamics/refs/heads/codex/logit-lattice-conference/review-package.zip) · [Public release receipt](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/blob/codex/logit-lattice-conference/docs/RELEASE.md)

The full handoff also carries the previously saved clean-logit arrays. They allow the finite-precision and conditional-label calculations to be rerun from all 384 vocabulary rows on CPU. Each row can be checked against the original forecast commitment.

The transfer trials use one shared document panel and one fixed checkpoint per model. The empirical intervals concern documents. The author-side review recommends a Theory submission. Its strongest objection is the gap between a certificate for an error box and an advantage in choosing actual output heads. The paper records how each claim was tested, including comparisons missed at the registered margin. [Independent review](docs/SECOND_REFEREE.md) · [Preserved negative results](REVIEW_ISSUES.md)

The reusable research skill is included under [skills/ml-theory-paper](skills/ml-theory-paper/SKILL.md). The handoff also includes source and checksums for third-party inputs and references. [Handoff guide](docs/HANDOFF.md) · [Reference index](docs/参考文献索引.md)

## Earlier training experiments and their public locks

The checkpoint protocols and their numerical locks are listed in the [evidence register](docs/CONFERENCE_RESULTS.md).

| Evidence | Protocol or numerical lock |
|---|---|
| Character-table protocol and training-only numerical forecasts | [protocol](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/612600fba349e889e45d4f45977dc6fd01d6749d) · [forecasts](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/bbfdbba63b1f14210af55909d19777aea27f79cf) |
| Transformer predictions, controls and scoring | [registered protocol](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/043aa632b4f6ad04d7f628d43ed45bd8c8f3fbb4) |
| Reuters independent text/model | [protocol](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/557101ff99dc3c4ecc4749027f1b6ff44239b8cd) · [numerical crossover and eight-width curves](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/6ef879d598e475b59df70119c727dbad92e10d55) |
| Pythia forward-only experiment | [protocol](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/557101ff99dc3c4ecc4749027f1b6ff44239b8cd) · [forecasts conditional on clean logits](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/90e6238a2e93b93b9a1592ee3595040c4ed96f4e) |

[Candidate elimination](docs/SELECTION.md) · [Prior-art comparison](docs/PRIOR_ART.md) · [Review issues and preserved failures](REVIEW_ISSUES.md) · [License](LICENSE). Research draft for discussion; no submission or authorship is registered.
