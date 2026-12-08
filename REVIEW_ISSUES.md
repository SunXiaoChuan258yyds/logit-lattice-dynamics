# 本轮缓存论文的审阅记录

## 对两位评审所提证据缺口的实测回答

- **免费榜单能否替代缓存。** 在 16 个随机抽到的新块上，免费规则的 11 次错误均由事前已封存的缓存选择改对。简单计数也能改对 10 次。最早两个选对但未优于免费规则的十月结果仍在正文。[预测](research/prospective-audit/selfrun-common-input/external-demand/block-holdout/predictions.json) · [全部结果](research/prospective-audit/selfrun-common-input/external-demand/block-holdout/RESULTS.md)
- **节省流量能否兑现成时间。** 同样候选输入、精确评分的两个强对照都比优化后的缓存更快；全数保留 6 个计时次序和早期较慢实现。两场公开评测确有其事；本机 64 项是基于这些名单的区块重放，未观测独立客户采购。[时间](research/prospective-audit/selfrun-common-input/external-demand/block-holdout/speed/RESULTS.md)
- **可达模型和最坏情形有什么联系。** 七份公开真权重给出有限严格下界，且首段四消息码不能覆盖十六个留出段。但所有实际文本中两两比较都检出了最坏损失；任意大最小失败名单只在显式数学构造上证明。[真实有限博弈](research/prospective-audit/selfrun-common-input/external-demand/finite-menu-game/certificate.json) · [成对比较审计](research/prospective-audit/selfrun-common-input/external-demand/finite-menu-game/pair-heldout.json)
- **逐段判断能否支持全程只买一个文件。** 第一批 16 块中，固定文件的领先量比跨文本标准误小一个数量级。精确改权反演表明只转移 0.3383% 的段权重即可打平。在另外 32 块上，冻结的 Unsloth 输给免费首选 Bartowski 0.01235619 nat。按文本配对的近似区间仍跨零。[新样本原始登记](research/prospective-audit/selfrun-common-input/external-demand/pooled-transfer/PROTOCOL.md)

- **实际发布者究竟用哪种验收。** 发布记录包含两项指标、固定参照、显存外的主机内存条件和最后一次确认。另一次公开中性表中的均值均有显示精度；零相关假设和固定数值门槛可给出相同汇总、不同的未定文本。最强可复核事实是该发布者按两项门槛部署了一份文件。其未公布的内部文本、配对协方差和原始日志仍会影响对原决策的逐位置重现。[原始来源](research/prospective-audit/selfrun-common-input/external-demand/sources/grouped-decisions/SOURCE-NOTE.md) · [公开边际标准误的敏感性分析](research/prospective-audit/selfrun-common-input/external-demand/joint-release/se-sensitivity/README.md)
- **真实模型是否也能因增加指标而需要更多信息。** 一对 Qwen 教师在 383 个位置上对每个共同可问的 KL 门槛给出相同答案，增加首选词要求后，单问 Bartowski 和 Unsloth 已能区分它们。七份真实权重使整张表所需的消息数从四增至七。其余 16 段有 11 段增加、5 段持平。隐藏身份和已标定的分数表是这个计数的前提。[独立原生重验](research/prospective-audit/selfrun-common-input/external-demand/joint-release/real-menus/INDEPENDENT.md)

- **少量抽查的强对照是什么。** 除恒保留、立即转换，还须算第一遍必需读取时免费测量转换尺寸、第二遍再决定的方案。27B 完整新档上，付费抽查在第 256 行才做决定，比按既有三次阈值免费转换多用 8,814,275 字节。把准确判断和抽查本身的净收益分别报告。[注册方案和各项成本](research/prospective-audit/selfrun-common-input/external-demand/native-holdout/paid-pilot/PROTOCOL.md)

- **首次完整转换和计数的精确耗时。** 在完整逐行账本写出后，汇总步骤把已读取的文件长度当作函数调用，导致进程退出。原始档案、保评分档案、逐行包长和先导决策均已保存。首次运行的精确阶段耗时未保存，文件字节数仍可由实物及逐行账本独立核对。恢复时单独保存完整还原和逐遍读取回执。[运行与恢复说明](research/prospective-audit/selfrun-common-input/external-demand/native-holdout/paid-pilot/RUN.md)

## 25 页稿的两个实质问题

两位回访评审均给 5/6，置信度 4/5，对应同一冻结提交 `b660d5744ae3f52b58c50b50f7b4be6311b9632a`。两份原评分别给出本地独立重算、未检查的实验及评分依据。[第一份原评](research/prospective-audit/reviews/2021585-returning-decision.md) · [第二份原评](research/prospective-audit/reviews/2021585-returning-menu.md)

1. 十月两个缓存的绝对误差分别为约 0.162 和 0.296 微 nat。第二次随机写入是在确定菜单后独立抽取；第一次写入已有历史用途。二者都选对，而免费公开总分也选对。下一轮检验的主要结果是按区块配对的真实行动损失差。公开名单、免费规则、区间、失败判据和 16 块等概率抽样均先于新输出封存。[留出协议及基线](research/prospective-audit/selfrun-common-input/external-demand/block-holdout/PROTOCOL.md)
2. 目录定理的最终浮点归约只覆盖指定词表、公开随机性、最多三亿位置、期望超额损失容差在零与一之间且含右端点。下界构造允许逐行变动。独立复核认可该数值接口上的结论；要外推到真实发布的网络，还需核对共享输出头和原生算术约束。当前摘要已列出参数范围及两份缓存误差。[目录定理](research/prospective-audit/selfrun-common-input/external-demand/native-sufficiency/random-writer/rate/catalogue.tex)

给部署者的单一待核问题是，其同一教师的比较请求通常可以合并到几次完整读取。当前用户指定继续使用公开评测记录；每条日志只确证其中记载的任务、候选和输入。区块试验与本机计时都可以据现有授权独立完成。选过的区块可能共享一本书或同一篇文章，这里只按登记的文本块总体解释抽样区间。

## 公开量化评测的复核问题

| 具体疑点 | 复核结果和证据 |
|---|---|
| 六个候选能否在第一批收回缓存写入时间？ | 在最初登记的实现上，16 个文本块全部失败。随后把两种实现都放到同样的两组位置上交错计时。在各组内固定位置后，六个候选一次共读的回本数由两组的 0/16、0/16 变成 16/16、16/16。一次共读也可以只转换到内存。文件布局、调用封装各自贡献多少仍未分离。[原始失败](research/prospective-audit/selfrun-common-input/external-demand/cross-evaluator/timing/actual-menu.json) · [四格交叉及完整计时](research/prospective-audit/selfrun-common-input/external-demand/cross-evaluator/ephemeral/crossover/README.md) |
| 一个确定性写入器的最坏情形能否说明私有随机写入也需要同样多的位？ | 对同一有界输入类和每个事先固定的二选一菜单，确定性写入须多于每坐标 9.3916 位。私有随机写入的上界是 2.90094 位，允许共享随机性的下界是 0.10030 位。随评估长度改变，固定词表下还可证明同阶上下界。充分性针对平均选择损失，原生全部诊断另行复原。[证明、原生程序见证和计算器](research/prospective-audit/selfrun-common-input/external-demand/native-sufficiency/random-writer/rate/README.md) |
| 较小的近似缓存是否只是在比较一种浪费字节的采样布局？ | 逐次核查 128 份随机计数文件后，只有 26 份落在首个实物的 243,836 字节以内。固定超限回退后再计费和比较选择。独立 Flash-Next 候选上，按文档评估可发现整体平均没有反映的翻转。[计费与回退](research/prospective-audit/selfrun-common-input/external-demand/native-sufficiency/sample-workload/README.md) · [另一公开来源](research/prospective-audit/selfrun-common-input/external-demand/flash-next/count-transfer/README.md) |
| 更强的类别采样基线能否追平决策？ | 将抽样的重复词元以计数压缩后，Qwen 和 Flash 两来源在两档预算、128 次写入上均未见点赢家翻转。较大档的候选侧置信区间在 14/14 个请求上放行容差，严格放行 13/14；坐标随机舍入对应为 14/14、14/14。容差动作在此持平。[压缩基线和同时区间](research/prospective-audit/selfrun-common-input/external-demand/native-sufficiency/count-confidence/CATEGORICAL.md) |
| 先看缓存再选题，还能使用固定候选对的界吗？ | 若符合条件的整个目录独立于写入币并对写入者保密，任意事后子集的存储阶为 min{NV, γ⁻² log₂ M}。若菜单本身受已有输出影响，需新随机文件才可消除这层选择依赖。六文件目录的全部十五个同时区间、单个物件的 57 个非平凡子集已分开计数。[证明](research/prospective-audit/selfrun-common-input/external-demand/native-sufficiency/random-writer/rate/catalogue.tex) · [候选侧实物核对](research/prospective-audit/selfrun-common-input/external-demand/native-sufficiency/count-confidence/live/catalogue/README.md) |

目前能用公开材料回答的是指定程序、文本、候选或重复计费情景的问题。日志可以确认三次完整评分，未公开运营者真实支付账单。若将论文用于一次具体采购，唯一须由使用方补充的条件是那次决定按什么计价、允许哪些请求共享一次实际读取。公开数据研究可以独立继续。[真实调用的时间记录](research/prospective-audit/selfrun-common-input/external-demand/native-holdout/halocline-runs/README.md)

## 本轮两位原审要求核实的决策条件

| 质疑 | 可复算的处理与结论 |
|---|---|
| 五个已知文件的最佳方案可能只需发送名次。 | 可信写方读 95,355,008 教师字节和 476,775,040 候选字节，只发一字节便覆盖全部 31 个非空子集。零原生缓存时所有两选一需 120 种消息，全目录冠军只需 5 种；六位前缀时分别为 8 和 1。[实物发送回执](research/prospective-audit/query-menus/sender-receipt.json) |
| 之前只测到廉价预测器全都合格，还有什么决策信息缺失？ | 在同一份物理 qeval 记录上改变未公开教师输出，单纯置乱在 4/8 面板排除了所有动作。允许修正尾部舍入后，八个面板都有反例；对任意随机动作，最坏期望超额下界均大于 0.01848 nat/位置。重新评分实际教师时，qeval 超容差错选仍是 0/8。[独立审计](research/prospective-audit/sparse-identification/independent.md) |
| 同一个真实输出头是否允许这些逐行自由的教师？ | 四个新文档，三份文件，12 个比较。4 位新增认证 0 个，原预测失败。6 位最强原生读者与带矩阵和实付半径的读者分别认证 8 与 7，交集 6，合用 9。9,216 次固定终端头实测搜索没有复写原前缀。独立实现验证了额外的那一项；该结果依赖四字节残差。[登记、逐项结果与复算](research/prospective-audit/head-conditioned/README.md) |
| “未来文件”是公开历史事实还是作者设定的读取顺序？ | 区分 2026 年 Qwen 教师文件和 2021 年 GPT-2 测试样例的真实外部发布日期、当下模拟的压缩写方、以及已知目录后再发排名。身份按文件与张量核对，维持同字节别名、一次精度转换核验失败及单序列的分母。实跑十份文件、880 个位置组合后，37 个不同菜单只观察到一次相对 qeval 的成对实质纠错，5 个全目录没有纠错。后发 Qwen 主目录的随机最坏下界达到 0.03556。[研究设计与实测](research/prospective-audit/chronological-release/OUTCOMES.md) |

前述反例限定在逐行可变化的数值接口；它们在已固定输入和权重的确定性网络上是否可达仍有距离。无需用户选择阈值即可完成查新、复算和评审。当前实际决策仍是把该成果用于教师模仿的容差审计，部署获益另行判断。

## 最终本地评审

最终英文 PDF 的 SHA-256 为 `11d84dc422c6236efb9013da71b9f6857dd4a8d8884deac37ad6be6cb69a1373`。两位固定审稿人均给 5/6、置信度 4/5。他们分别从实际候选数组验证了简单固定 i1 对照和振幅范围，并保留单一发行方及 KL 与任务表现不同向的保留意见。[原始终审一](research/prospective-audit/reviews/11d84-paired.md) · [原始终审二](research/prospective-audit/reviews/11d84-fresh.md) · [历次变更](research/prospective-audit/版本复盘.md)

## 两位评审对上一版的分歧

13 页稿收到 5/6 和 4/6。随后加入发布者预设的四项外部决策，并在评分前公开全部预测。四项主任务均无需纠错。32 个预选小窗口中仅一次纠正教师 KL 的实质错误，所选模型反而少答对两个末词。本次定稿将主张限于固定面板和既定指标的可核验认证。需要读者判断的是这项数值保证对其评估流程的价值。无须额外判断即可运行完整复算。[协议与结果](research/prospective-audit/external-tasks/README.md) · [较低评分的原评语](research/prospective-audit/reviews/5dc2902-fresh.md)

## 此前定稿的复核入口

同一份 15 页稿的两份独立本地评语均为 4/6。两位都要求核实从完整缓存能否给真实选型提供保证，以及真实误选究竟依赖多窄的预算带。此次在 96 个实际位置逐字节验证了 12 位不足、16 位首次能保证唯一合格文件且不能保证严格名次，同时保留两种便宜点读法已选对的全部场合。[逐版评语](research/prospective-audit/版本复盘.md) · [实际相容输出](research/prospective-audit/native/fullword/WITNESS.md) · [两字段证明及重放](research/prospective-audit/native/fullword/normalizer/README.md)

独立容量测试的两套原生分词在 96/96 篇的 128 词元前缀上不同。原六候选登记失败。模型前向之前已公开修订，只比较共享实际前缀的五个独立权重，并保留原始 96 篇。该测试能评估固定容量、指定分词和给定语料上的点选择与认证成本；跨厂商原生部署的差异尚无可比结果。[初始口径](research/prospective-audit/tiny-deployment/PROTOCOL.md) · [预检及修订](research/prospective-audit/tiny-deployment/AMENDMENT.md)


## 追加研究的证据与反对理由

1. 原教师、点读法和可证实的选择分别回答不同问题。常用读法在五文件市场面板和 GUM 均选中 Artemis。论文仍缺“当前默认设置真实选错且修正能改善部署”的市场反例。保留全部点估计与配对文档区间，见 [市场测量](docs/MARKET_RESULTS.md) 和 [GUM 结果](results/market-corpus/README.md)。
2. 同一回读顺序在两份完全相容的 FP32 教师上分别需要 8 与 20 例。这是读取成本不能由前七例唯一确定的下界，未估计哪种教师在自然训练中常见。两个端点都来自全部五个候选。可复算 [区间与物理见证](research/verification-cost/forecast/README.md)。
3. 把各行独立变化换成同一未知输出置换，SmolLM2 的指定候选对仍能翻转，Qwen 的指定候选对则有严格同向上界。SmolLM2 的替代输出层需要冻结输入嵌入及隐藏态，并对输出单独改写。精确负例和该约束范围见 [实验说明](research/verification-cost/README.md)。
4. 独立模型 LFM2 的 35/48 最小读数否定了原计划的半数预算。此前较松的下界和失败预测都保存在版本历史和 [预注册记录](docs/MARKET_CROSS_FAMILY_PROTOCOL.md)。可用 [整数证据](research/verification-cost/lfm-exact/README.md) 复核。
5. 希望读者复核的单一研究判断是，固定面板上的信息下界能否单独支撑论文的主要贡献。无需这个判断即可运行所有复算。作者侧评分均标明对应稿件；实际会议评审尚未发生。


## 五个公开量化文件及证书

附录中对有界抽样误差条补全了独立性前提。原系数要求同一位置的正负两项也独立；只要求每对与其他对独立时，给出放宽后的 $\sqrt{2}$ 倍半宽。实际独立抽样代码和旧技术说明均使用前一条件。[主文附录实现](paper/transfer-method.tex) · [逐项推导](docs/RESIDUAL_PACKET_THEORY.md)

整稿审阅另提出事后固定顺序对照。先对缓存推荐的首选与次选按各案例区间宽度排序，首八例及次序与自适应策略完全相同；按对全部对手的宽度最大值或总和排序也都只读八例。该面板能说明选例比随机次序节省读取，不能把这部分节省归给根据已读结果调整优先级。此对照列为审阅后新增。[三套固定顺序的逐步整数界](results/market/fixed-orders.json)

基于整稿意见，用原有 LFM2 数据另行登记并检验未读过的回读成本。48 篇中，第 35 篇才有保证；预设上限 24 篇的预测失败。给定两种缓存时只能把必要读数夹在 32 与 35 之间。[盲于新成本的协议](docs/MARKET_CROSS_FAMILY_PROTOCOL.md) · [原始数组哈希与结果](results/market_cross_family/README.md)

最主要的边界是同一外部面板上的可证决策与新文档上的表现。21 个案例的确定性证书逐行量化缓存许可的教师；换用新文本后须重新评估。独立 GUM 面板保留十对实测次序，其置信区间反映这批文档的抽样。浮点置换使用实际教师的尾部 logits，多行能否由同一个已训练网络同时产生仍缺证据。第三方已经在自己的数据上发现 Artemis 优于 Unsloth，本研究的预注册比较涉及五个文件和回读成本。[观测权限与见证](docs/MARKET_INNER.md) · [出版者原结果与来源](docs/MARKET_SOURCES.md) · [实验与复算](docs/MARKET_RESULTS.md)


## 本轮核验与已修正的问题（2026-12-07）

- **LFM2 原生后端差异。** 在相同文件、文章和位置上，CPU 与 Vulkan 的教师分布差异足以改变 40 对完整教师候选的次序。保留原 Vulkan 面板，另封存 CPU 复验、原始权重教师和官方服务器对照。两后端对当前最优候选作出了相同选择。关闭 Vulkan 的 Flash Attention 大幅改善两篇诊断文章；个别算子的根因仍未确定。[跨后端实测](docs/LFM_BACKEND_RESULTS.md)
- **数值区间。** 固定 CDF 误差 2×10⁻¹³ 在大词表不成立。已用实际整数 CDF、向外舍入和高精度常数重新审计。对 Qwen 做全行检查时，最初实现对 2 的整次幂附近的浮点数使用 log2 取整，部分上界会越过泰勒展开所需区间，程序中止。改为从二进制尾数和指数确定范围，加入整次幂回归试验，并从头重跑。此前能通过的面板与新 Qwen 数值界分列。[数值核查](docs/RESIDUAL_NUMERIC_AUDIT.md) · [回归测试](tests/transfer_packet_audit.py)
- **研究判断。** 同一 BF16 头部采取另一种尾部读法，纠正了 SmolLM 的有限面板误选；已知 Qwen 面板的误差反而增加。按位置调节剩余抽样字节是一项回顾性发现，另用事先锁定的 160 个未用位置检验。两个问题均保留比复杂方案更好的简单对照。个人交付包含资料、未命中预测和独立审查意见。[预留位置协议](docs/VARIABLE_RATE_PROTOCOL.md) · [同字节读法协议](docs/GROUPED_TAIL_HOLDOUT.md)


## 稀疏教师评分与等字节选层

| 审阅问题 | 本轮检查与结论 |
|---|---|
| 公共工具的自评分能否保证两个候选的真实次序？ | 从两者得分中同时减去自评分不会改变次序。压缩改变教师对两个候选的对数概率差所取的期望；舍入后的质量保护及逐行截断也需按源码执行。公开 Qwen 比较缺少可供本研究验证的完整教师行。[源码与实际用途](docs/RANK_CONSUMER.md) · [定理与反例](docs/RANK_CERT_THEORY.md) |
| 新证书在真实模型上增加了多少可判定次序？ | 在 EWT 五个固定头候选的十对排序中，用原始隐状态的矩摘要只判定 7 对，未达至少 8 对的预测。以头部舍入区间和尾部概率上限为基线，加入自评分约束在三个 K 下均未增加整批可判定数。[预注册与数据](docs/RANKING_PROTOCOL.md) · [基线比较](docs/RANK_FLOOR_AUDIT.md) |
| 同权限下是否有更强、更便宜的基线？ | 持有教师隐状态、原始矩阵和对应 CPU 内核时，保存 1,152 字节的 BF16 隐状态，再作一次输出投影，能逐位重建 EWT 面板的全部教师 logits，全部 21 对排序可复现。只接收外部 top-K 缓存的读者缺少这些输入。[实现与资源条件](docs/RANK_HIDDEN_CONTROL.md) |
| 同一磁盘预算下，哪种反序会改变最终决策？ | 30 个单层候选的 GGUF 均为 267,567,680 字节。默认 K 的四对反序均小于预设实际差距，所选层与真值相同。K=512 的 154 对反序中有 21 对达到阈值，所选层的完整 KL 增加 0.00011353 nat/token。[选层汇总](results/layer-selection/summary.json) |
| 能否把全部反序归于均匀尾？ | 同一批真实候选、相同 top-K 词标下，K=512 的单独尾部均匀化重现全部 154 对反序。默认 K 的单独头部舍入与残余质量改变重现全部四对；均匀尾单独只重现其中一对。原 FP32 算式与升至 binary64 的完整算式在三个 K 的总体次序相同。[探索性分解](results/layer-selection/ablation-summary.json) |

作者侧独立评审给出 4/6（弱接收），可信度 4/5。单一小型架构、默认设置选对最优层、强基线在相同读者权限下的表现，共同限制了贡献的适用范围。现有证据未达到强接收的判断。[本轮独立评审](docs/RANKING_REFEREE.md) · [结果与命令](docs/RANKING_RESULTS.md) · [独立数学核验](docs/RANK_MATH_REVIEW.md)

## 此前版本的审阅记录

## Equal-cost and deployment revision, 6 December 2026

The external writer review found a broadcast threshold in gradient quantization and a uniform-tail teacher cache in a separate scoring system. A deployed U4 teacher writer with the precise partial-read decision still has no verified example here. A margin-sensitive arbitrary-packet alternative gives a lower/upper complexity comparison, with 425 decisions and 727 abstentions at 64 prescribed plus 64 sampled coordinates on the retrospective packet panel. The new prospective sparse experiment missed its joint target on every checkpoint. The prior itself and its byte charge are both part of that comparison. These limitations accompany the theory submission recommendation. [Pinned sources](docs/WRITER_IMPLEMENTATIONS.md) · [Frozen comparison](docs/SPARSE_TAIL_PROTOCOL.md) · [Raw outcomes](results/sparse-tail/README.md) · [Revised local editorial assessment](docs/DEPLOYMENT_EDITORIAL_REVIEW.md)

两份本地评审对首稿给出 4/6。加入无需读入干净行的下游核验器、分块相位对照及新语料后，[新版独立审稿](docs/FINAL_CACHE_REVIEW.md) 仍建议 4/6。关于部署适用范围暂缺第三方证据。关于预算位、完整码本、同字节稀疏编码、读权限和近邻工作的逐条证据与修订见 [当前研究结论](docs/CACHE_RESULTS.md)、[独立审稿](docs/INDEPENDENT_CACHE_REVIEW.md) 与 [含贡献披露的审稿](docs/STRONG_REFEREE.md)。

## 先前版本保留记录

# 稿件复核记录

**本轮判断：建议以 Theory 类型投稿。** 独立复审确认，有限误差盒中的概率加权界有最优常数，已知 logits 时还可以限制继续搜索原点的潜在收益。同时，预注册的两个真实输出头实验均未证明该指标比简单基线更适合在普通配置中选优。原稿的“大修”意见和本版复审均随包留存。[本版独立复审](docs/SECOND_REFEREE.md) · [前次独立审查](docs/FINAL_REFEREE.md)

| 审稿疑问 | 已做的检查及结论 |
|---|---|
| 是否只是已有的反向算术–几何均值界？ | 原始 70m 行上，经典 Specht 界给出 5.274，本方法为 5.266。加权中心处前者为 3.729，后者为 0.0000581。证明利用各坐标概率和误差半径，还给出单一分数坐标的锐常数及最优原点夹逼。[证明](paper/finite-center.tex) |
| 没有标签时，预算判对能说明模型选得更好吗？ | 两个模型共 18/18 次判对预算。三种简单方法成绩相同。十二个自然操作配对区间中十一个跨零。已取消优越性主张。[OPT](results/transfer/README.md) · [1B](results/transfer-1b/README.md) |
| 能否从 EWT 推断真实条件目标分布？ | 对均匀替换、总量受限替换和条件 KL 邻域都可构造极值。一个上下文的单个目标词无法验证所选邻域。[证明](paper/decision-proof.tex) · [数据](results/decision-radius/summary.json) |
| 核心数字能否从存档复现？ | 数字重建使用保存的配对观测、已封存预测和确定性脚本。真实 GPU 采集命令、权重、档案和输入校验和分开提供。[数据说明](docs/DATA.md) · [移交指南](docs/HANDOFF.md) |

## 上一版实验的核查记录


**Decision to discuss.** Is a paper on *controlled randomized output quantization and its limits* of sufficient interest at the intended venue? The evidence supports a rank-sensitive population theory and a measurable failure of forward-only intuition during training. A claim to explain general BF16 loss spikes would need new evidence. The [one-page decision brief](paper/decision-zh.pdf), [paper](paper/main.pdf), [independent proof audit](docs/REFEREE.md), and [prior-art comparison](docs/PRIOR_ART.md) support this decision.

| Concern | Direct check and disposition |
|---|---|
| Jensen, standard interpolation or a temperature may explain everything. | Jensen orders scores at one state. The explicit rank law also predicts timing; the retrospective common-rate oracle incurs about 5.6 times the MAE of the sealed predictor. The calibrated temperature model gets the network signs but misses the coarse draw change by 0.633/0.608 nat. The ordered-uniform mixture, fixed-input loss ordering and interpolation are credited to existing work. |
| A first-step crossover formula is misapplied beyond a cell. | At Reuters spacing 1, 5,357 of 101,820 initialization-by-token rows exceeded the spacing. A separately implemented integration over every cell gave −0.323181 versus −0.323289 from the extrapolated expression and −0.323175 from direct sampling. Only 5.26% of rows violate the premise, but the guarantee *fails* there. All eight widths remain in the score. The original raw field called `integrated` is the extrapolation; `results/onset/integral-audit.npz` stores the corrected unrestricted integral. A binary example has at least five crossings outside the theorem's scope. [Code and figures](docs/REFEREE.md) |
| Shared parameter updates may cancel rather than learn the target. | Two equiprobable contexts with opposite binary targets and the same logit row have zero gradient at tied logits. The conditional-row theorem does not extend as an identity to a Transformer. We tested two changes in loss with all parameters trainable and six initializations. Brown and reviews share those runs. There is some document reuse across the character experiments. The Reuters test partition is independent of them. |
| The observed sign reversal could identify the wrong cause. | At coarse width both shared and independent phases reverse the two slopes in the Transformer. The under-0.02 constant-temperature accuracy requirement fails. The fixed arm stays flat through step 32, then its loss rises by step 128. The forward-only calculation at width 32 fails badly on Pythia. These are retained outcomes. [Transformer](experiments/TRANSFORMER_RESULTS.md) · [Pythia](docs/CHECKPOINT_RESULTS.md) |
| Artificial spacings may be irrelevant at commonly used precision. | On unshifted Pythia no row was in the strong-spacing regime; the 95% document intervals of the terminal cast on both sources lie inside ±0.002 nat/token. Earlier studies of native instabilities include GEMM errors plus optimizer and trajectory feedback. The current test cannot attribute their spikes. |
| The new gap results might depend on fitted test hyperparameters or measured summaries. | The protocol and numerical commits precede revealed trajectories. The table comparator optimizes its common fraction directly on test trajectories; Reuters also compares an independent two-point calibration baseline. Forced-grid frozen Pythia predictions condition on actual clean logits; this part is an operator test, not a forecast of training. |

**Offline check.** Extract `review-package.zip`, open `paper/decision-zh.pdf` and `paper/main.pdf`, then run `python reproduce.py` using installed NumPy and Matplotlib. The ZIP contains all 42 Transformer document score files, the table states, Reuters direct and unrestricted integrals, frozen Pythia records, source, protocols and numerical forecasts. No third-party texts, model tensors, remote credentials or private repository history are needed for this check. Run `python tests/theory_check.py` for independent exact small cases.
