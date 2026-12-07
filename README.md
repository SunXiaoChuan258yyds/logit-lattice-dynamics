# 教师缓存能否证明量化模型的选择可靠？

本分支给出两个新家族、四个预注册面板和另取128篇文章的独立检验。8位教师缓存为四格首选都给出确定性容差保证。所有廉价点读者在这四格也选对了冠军。以24篇文档为例，经典调度上界与可产生相同初始字节的单精度反例共同给出最坏追加读取比19。先行工作、失败预报、真实字节与覆盖范围在正文分别列出。

Qwen 的全部五档公开下载预算检验还发现一个实际误选：在双文件预算上，两种廉价规则都选了多损失 3.15 倍容差的文件。购买 8 位后，确实有相同字节的输出数组让两个文件分别输过容差。在四文件预算上，使用已存的行最大值条件为同一选择节省 5,959,680 个教师字节。另一项等大小的 SmolLM2 两文件试验中，12 位认证一个，16 位认证两个，严格次序仍未获证。

[新版论文](paper/main.pdf) · [中文结果与数据入口](research/prospective-audit/README.md) · [预先记录的预测](research/prospective-audit/predictions) · [128篇外部检验](research/prospective-audit/transfer/results)

从仓库根目录复算核心表：

~~~text
python -B research/prospective-audit/verify.py
~~~

## 前一阶段研究记录

# 压缩教师缓存能选对量化模型吗？

在 Qwen3.5-0.8B 的五个公开量化文件中，四种缓存读法在外部 168 个位置与独立 GUM 的 24 篇文档上都选中稠密教师的首选 Artemis。外部面板上，top-512 均匀尾把 Romarchive 与 Static 的次序颠倒。只看 1,032,192 字节的缓存时，任一候选的最优性还缺少保证。按事先规定的顺序打开 21 个案例中的 8 个，即可保证所选文件的平均 KL 距最优不超过 0.0001 nat/词元，随机顺序的中位数为 14 个。对任意七案例组合，均能给出与所见字节完全相同的 FP32 教师使该选择超出容差；所以在逐行独立、只认缓存的条件下，8 个案例恰好必要且充分。[主文 PDF](paper/main.pdf) · [中文摘要](paper/decision-zh.pdf) · [五候选实验与证书](docs/MARKET_RESULTS.md) · [复算说明](docs/MARKET_REPRODUCTION.md)

在 LFM2 的 16 个候选上，同一排序读完 48 篇中的 35 篇便能证实冠军，随机次序的中位数为 43。预先登记的“至多一半文章”预测失败，“少于随机中位数”成功。事后构造证明，任读 34 篇，未读教师行仍有与两种缓存字节完全一致的 FP32 输出，使首选比次选至少多损失 0.0005371 nat/词元，超过 0.0001 的容差。在各行可独立变化的条件下，35 篇恰好必要且充分。[跨模型预注册](docs/MARKET_CROSS_FAMILY_PROTOCOL.md) · [固定与随机次序结果](results/market_cross_family/README.md) · [35 篇的最小性证明与复算](research/verification-cost/lfm-exact/README.md)

**哪一步能预知核验工作量？** 在 Qwen 相同的五个候选上，固定整条读取顺序。七个案例读完，两份相容的 FP32 教师仍给出完全相同的缓存和 56 行完整回复。一个第 8 例通过，另一个第 20 例才通过；当时可计算的区间恰为 [8,20]。任何单点预报至少会在其中一份教师上错 6 例。在 SmolLM2 上，给 236 行同时施加同一个词表置换，也能保持全部头部字节、使第 26 层对第 8 层的优劣发生实质翻转。[成本预测及精确见证](research/verification-cost/forecast/README.md) · [共享输出约束与测量](research/verification-cost/README.md)

**研究判断。** 推荐这项固定面板、指定输出格式下的验证成本研究立项。Qwen 的 8 例、LFM2 的 35 篇均有达到它的读法和排除更少读取的数值证明。LFM2 否定了预先登记的半数预算预测；两份 Qwen 教师进一步给出前七例以后绝对成本仍不可辨识的实例。真实已训练教师的分布、其他库的误选率以及实际部署净收益仍缺直接测量。[英文主稿](paper/main.pdf) · [首版作者侧独立评审 4/6](docs/MARKET_FINAL_REVIEW.md)

对增补稿的未参与研究的本地代理盲审给出 **3/6（弱拒），置信度 4/5**。评审逐项复核 8/21、35/48 和 8/20。最有力的拒稿理由是跨库的绝对成本预测失败，实测市场面板中更简单的读法均选对首名。评分对应锁定的匿名稿，随后终稿澄清了替代输出的构造、激活接口和附录引用，并补入主动模型选择文献。现有证据支持固定面板研究，尚未达到本轮独立评审的强接收标准。[完整独立评审](docs/VERIFICATION_COST_REFEREE.md) · [评审后修订](research/verification-cost/REVISION.md)

加入跨模型复核前的英文主稿共 17 页。本地独立整稿审阅给出 **4/6（弱接收），置信度 4/5**。最强反对意见是现实市场的四种点估计已全部选对冠军，八案例证书的读取成本对新候选库有多强的外推力仍缺证据。审阅中提出的三种事后固定顺序也都只需八例。所有分数均为作者侧本地评审意见。[五文件版本完整评审](docs/MARKET_REFEREE.md) · [事后固定顺序](results/market/fixed-orders.json)

以下各节保留此前面板、负结果和各版审阅记录。

**同一份教师缓存可以选错模型，错误的大小取决于候选对、尾部读法和评估了哪些位置。** 在 30 个等体积的 SmolLM2 干预中，默认设置选对了层；缩到 top-512 后选中了真实排第 21 的层。用相同缓存把尾部读成一个事件可以纠正该选择，但同一规则在预留的 Qwen 面板上增大了误差。LFM2 的独立核查还发现，切换推理后端会使完整教师的 120 对候选中有 40 对交换顺序，两个后端仍选同一最优层。

在同总字节的 Qwen 预留试验中，根据教师的剩余质量调节各位置的抽样数量，精确条件标准差从 24.51 降至 8.54 微 nat。三种方法的 32 个种子均选对了这个面板的赢家。全量基准、失败预测、成本和外推范围在研究结果中分列。[英文主文](paper/main.pdf) · [中文摘要](paper/decision-zh.pdf) · [研究结果及复算](docs/TRANSFER_RESULTS.md) · [配套证明和此前研究](paper/companion.pdf) · [本地独立评审](docs/TRANSFER_REFEREE.md)

从本仓库根目录，在安装 requirements.txt 后运行：

~~~shell
python reproduce.py --transfer-only --output reproduced
~~~

命令从归档逐位置资料重建核心表，含 20,480 个外部位置的参考预算研究、未用位置的两项检验和两个后端的 16 候选面板。去掉 `--transfer-only` 可同时复算历史实验。原始推理与回读权限见[资料和许可](docs/TRANSFER_ASSETS.md)。用于后续研究的选题与写作流程随包附在 [ml-theory-paper 技能](skills/ml-theory-paper/SKILL.md)。

## 上一版独立审稿判断

未参与设计的本地审稿人对上一版英文稿给出 **4/6（弱接收），可信度 4/5**。受控的误选与可复核的实测支持发表讨论。最强限制是默认精度和第二个原生模型均选对最优层，外部部署只有一对候选，无法据此推断其他模型的误选频率。另一位审稿人在提出同字节读法和分配对照后披露其参与。稿件尚未向会议提交。[整稿独立审阅](docs/FINAL_TRANSFER_REVIEW.md) · [含研究贡献披露的审校](docs/TRANSFER_REFEREE.md)

## 上一版的 SmolLM2 研究记录


在 SmolLM2-135M 上分别只量化一个 Transformer 块，30 个候选文件的大小完全一致。按完整教师分布计算，WikiText 测试集上第 26 层最适合量化。公开评分规则的默认设置 K=32,768 也选中第 26 层，435 对比较中有 4 对次序相反，差距均低于预设的 0.0001 nat/token。将缓存缩到 K=512 后，评分选中了真实排名第 21 的第 8 层，平均 KL 多出 0.00011353 nat/token。[中文结果与复算入口](docs/RANKING_RESULTS.md) · [英文论文](paper/main.pdf) · [中文摘要](paper/decision-zh.pdf)

两次预注册分别检验整网候选排序和等字节选层。文中保留未达到的预测、同权限下直接重放教师输出层的对照，以及头部舍入和尾部均匀化的探索性分解。[整网协议](docs/RANKING_PROTOCOL.md) · [等字节选层协议](docs/LAYER_SELECTION_PROTOCOL.md) · [原始测量](results/layer-selection/measurements.csv) · [版本与资料](docs/RELEASE.md)

上一版作者侧独立评审给出 **4/6（弱接收），可信度 4/5**。评审认为现有证据支持讨论压缩评分的可靠性，尚不足以给出强接收判断。该评分对应 2026-12-06 的旧稿。[完整评审报告](docs/RANKING_REFEREE.md)

## 此前的缓存编码与部分读取研究

下文保留原有研究记录。此前论文、摘要及其当时的完整材料可在固定版本阅读。[上一轮交付快照](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/tree/05f3b7dcaf3cb1625ee1122ded24ff5800df4055)

### Optimal Encoding and Partial Readback of Logit Caches

**When does reading two blocks of a rounded logit cache determine whether its realized forward KL exceeds 0.01 nat?** The answer depends on what the reader knows about the writer. With a shared threshold the sharp individual-query count is determined by the number of consecutive verdict runs. With arbitrary adjacent outputs even an adaptive reader can need more than half the blocks on exactly the same packet.

[Supporting volume](paper/companion.pdf) · [中文一页摘要](paper/decision-zh.pdf) · [Evidence and failed predictions](docs/CACHE_RESULTS.md) · [Final independent assessment](docs/FINAL_CACHE_REVIEW.md) · [Release and verification](docs/RELEASE.md) · [Reusable research skill](skills/ml-theory-paper/SKILL.md)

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
