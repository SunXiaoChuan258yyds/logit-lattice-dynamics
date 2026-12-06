# 稀疏教师缓存能否选对量化模型？

在 SmolLM2-135M 的 30 个等字节候选中，完整教师分布选中第 26 层量化。只保留 32,768 个词的教师缓存也作出这一选择。将保留词数减到 512 后，缓存选中第 8 层，在完整教师分布下排名第 21，每个预测位置平均多损失 0.00011353 nat。这个结果来自同一个检查点上的真实量化和原生推理。此前公开的 Qwen3.6-27B 比较提供了实际应用场景，其完整教师输出没有纳入本研究。[英文论文](../paper/main.pdf) · [中文摘要](../paper/decision-zh.pdf) · [公开工具及其版本](RANK_CONSUMER.md)

## 两次预注册分别检验了什么

| 数据与干预 | 预先要回答的问题 | 结果 |
|---|---|---|
| 英语网络树库 EWT。48 篇文档，每篇 4 个位置。五个候选保留同一 BF16 输出头，各以一种精度量化整网；另加两种默认量化。 | K=512 是否使十对固定头候选中至少一对出现达到 0.0001 nat/token 的整批反序？按原始隐状态计算的矩摘要能否至少判定八对？ | 十对均无整批反序。摘要区间判定七对，均正确，余三对未定。两项预测均未达到。个别位置和文档确有反序。[协议](RANKING_PROTOCOL.md) · [逐对测量](../results/candidate-ranking/pairs.csv) · [汇总](../results/candidate-ranking/summary.json) |
| WikiText-103 raw 测试集。59 篇文章，每篇 4 个位置。对第 0 至 29 层分别把七个矩阵改为 Q8_0。 | 在默认 K=32,768 下，是否至少有一对整批反序达到同一实际差距阈值？缓存选中的层是否造成至少同样大的额外损失？ | 435 对中有 4 对反序，均低于阈值；完整教师与缓存均选第 26 层，额外损失为零。两项默认设置的预测均未达到。[协议](LAYER_SELECTION_PROTOCOL.md) · [逐对区间](../results/layer-selection/pair-summary.csv) · [汇总](../results/layer-selection/summary.json) |

第二次实验的 30 个文件均为 267,567,680 字节，每个较教师减少 3,317,760 字节。每次只改一层的查询、键、值、注意力输出和三个前馈投影，另外 265 个张量逐项核对类型、形状和 SHA-256。教师及 30 个候选各有 236 个完整词表输出，每个输出含 49,152 个原生 FP32 logits。随包保存的 576 维 BF16 隐状态与教师的原生输出矩阵能按位重放全部 31 个输出流；用另一公式复算全部 7,080 个完整 KL，最大绝对差为 $1.41\times 10^{-15}$ 以内。[生成命令](LAYER_NATIVE_SOURCE.md) · [张量及输出哈希](../results/layer-selection/manifest.json) · [独立复算记录](../results/layer-selection/replay-verification.json)

## 总体排序、选层与不确定性

| 保留词数 K | 435 对中反序数 | 真实差距至少 0.0001 的反序数 | 缓存所选层 | 所选层真实排名 | 额外完整 KL（nat/token） |
|---:|---:|---:|---:|---:|---:|
| 512 | 154 | 21 | 8 | 21 | 0.00011353 |
| 8,192 | 11 | 0 | 26 | 1 | 0 |
| 32,768 | 4 | 0 | 26 | 1 | 0 |

表中为 59 篇文章等权的样本结果。每次配对重采样抽整篇文章、保留其四个位置，重复 10,000 次。默认设置同时考察完整教师与缓存的两组 435 个差值，没有一对的两个同时区间排除零且符号相反。重采样中两者最优层不同的比例，按 K=512、8,192、32,768 的顺序分别为 90.40%、14.30%、6.91%。这些数描述文档差异，模型检查点始终相同。K=512 和 8,192 是预先列出的次要设置。[逐位置表](../results/layer-selection/measurements.csv) · [重采样规则](LAYER_SELECTION_PROTOCOL.md) · [统计实现](../experiments/rank_layers_summary.py)

## 反序来自哪一步

固定实际写入器选择的词标和每个候选的完整输出后，可以分别替换保留词的概率和遗漏词内部的概率分配。以下三列均以 binary64 计算，继续使用原来的逐行截断和平均规则。头部舍入同时改变分给尾部的剩余质量。

| K | 精确头部概率，尾部均匀 | BF16 头部概率，保留真实尾部形状 | BF16 头部概率，尾部均匀 |
|---:|---:|---:|---:|
| 512 | 154 | 1 | 154 |
| 8,192 | 10 | 1 | 11 |
| 32,768 | 1 | 4 | 4 |

各项均按相对完整教师的反序对数计。K=512 时，单独均匀化尾部重现原评分的全部 154 对反序和第 8 层的选择。K=32,768 时，单独舍入头部并改变其剩余尾质量重现全部四对反序，其中一对单独均匀化尾部也会反转。三个 K 下，从完整 binary64 算式换回原顺序的 FP32 消费端均未改变任何整批次序。此项分解由审阅者在研究者查看完整 WikiText 排序前提出，属于探索性补充。[公式和命令](LAYER_NATIVE_SOURCE.md) · [21,240 条位置记录](../results/layer-selection/ablation.csv) · [交叉归因与保护分支](../results/layer-selection/ablation-summary.json)

## 不同读者能知道什么

对于完整教师概率 $p$、归一化的重建分布 $a$ 和两个候选 $q_A,q_B$，比较的真实差值为 $p^\top(\log q_B-\log q_A)$。改用 $a$ 后，误差为 $(a-p)^\top(\log q_B-\log q_A)$。减去公共自评分不改变两候选之差。在线性 logit 家族 $z_0+B\theta$ 中，以 $p=q_0$ 为基点，所有邻近候选对的次序能保留，当且仅当 $B^\top a=B^\top p$。定理以归一化分布刻画风险；数值实验还按源码处理保护分支和逐行截断。[理论条件与证明](../paper/rank-main.tex) · [反例与可判定区间](RANK_CERT_THEORY.md) · [数学审校](RANK_MATH_REVIEW.md)

- **只收到稀疏缓存。** 在 EWT 的十个固定头配对上，利用头部概率的舍入范围及尾部概率上限，三个 K 分别判定 5、10、10 对。再加入教师自评分所给约束，这三个判定数没有增加；默认 K 的平均区间宽度缩短 1.45%。能判定的次序与实际发生反序的次数是两个不同量。[240 个区间比较](../results/rank-floor/pairs.csv) · [证书适用条件](RANK_FLOOR_AUDIT.md)
- **能在写入时取得教师隐状态，重放时可用原始输出层。** EWT 上每行保存 576 个 BF16 值，共 1,152 字节，加上共享的 56,623,104 字节输出矩阵，在指定 CPU 内核上再执行一次教师输出投影，即可逐位恢复完整教师 logits。所有七个候选的完整 KL 和全部 21 对排序均可复现。另一种方案每行再保存四字节总变差半径，以 binary64 输出投影重算，也能判定 21 对。[资源及实测误差](RANK_HIDDEN_CONTROL.md) · [全部候选对](../results/candidate-controls/pair-orders.csv)

本轮作者侧独立评审给出 **4/6（弱接收），可信度 4/5**。审阅认可真实等字节选择与可复算的负结果，同时指出证据集中在单一小型架构，默认缓存也选对了最优层。现有证据不足以支持强接收判断，评分不代表会议决定。[独立评审](RANKING_REFEREE.md) · [审阅问题与处理](../REVIEW_ISSUES.md)

## 复算命令

在仓库根目录运行。第一组读取已经发布的测量，检查评分器的小实例及理论边界，并分别复算 EWT 和 WikiText 的汇总。所需环境为 Python 及项目依赖。

```sh
python tests/rank_consumer.py
python tests/rank_cert_theory.py
python tests/rank_floor_audit.py
python experiments/rank_summary.py
python experiments/rank_layers_summary.py
```

以下为原生重放。Windows x64 下载固定版本权重和 llama.cpp CPU 库后，可在与原记录兼容的 Alder Lake 后端用已发布隐状态验算完整 WikiText 面板。最后一行将探索性分解表写回所给结果目录，独立复算时可传入结果目录的副本。

```powershell
python experiments/rank_native_fetch.py --output build/native-ranking
python experiments/rank_layer_replay.py --cache build/native-ranking --release results/layer-selection
python experiments/rank_layer_ablation.py --cache build/native-ranking --release results/layer-selection
```

从头构建量化候选时，EWT 的五种固定头及两种默认预设、WikiText 的 30 个等字节干预各有独立入口。WikiText 原始 Parquet 的解析还需要 `pyarrow`。公开 Qwen 分数没有这里所需的完整教师真值，Windows 的 NumPy 消费端复现也未作原生 Apple MLX 逐位等价声明。[EWT 权重、语料及命令](RANK_NATIVE_SOURCE.md) · [WikiText 原始数据及命令](LAYER_NATIVE_SOURCE.md) · [公开评分器精度与范围](RANK_CONSUMER.md) · [审阅问题记录](../REVIEW_ISSUES.md)
