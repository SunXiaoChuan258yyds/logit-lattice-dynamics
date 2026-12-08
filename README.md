# 两两比较何时足以保证模型选择？

**本地同稿双评为 6/6（强接收）与 5/6（接收），两人置信度均为 4/5。** 英文论文受审提交为 \`a4260b50f94aabf9379f4742df30e3cae7e21aac\`。49 张核心表共 39,941 字节，标准 UTF-8/LF SHA-256 为 \`804f9a1afe6335954518de761a7c6dd357e6eceed44b20271c124e652f1d23f0\`。[强接收原评](research/prospective-audit/reviews/46b260c-returning-decision.md) · [接收原评](research/prospective-audit/reviews/46b260c-returning-menu.md)

一个真实 Qwen 量化目录给出了可逐文件复查的反例。在同一段文本和 0.0114 nat 容差下，全部十五对文件各自都有合格选择，一个三元菜单却没有。按三项已算出的概率随机选文件，最坏期望超额仅 0.00685435 nat。另一个真实运营者的公开数表则允许严格证明，在任意容差及全部 65,535 个菜单上，两两测试都足够。两项外推到 24 篇新文档的预测均失败。 [新实验、证明与复算](research/prospective-audit/selfrun-common-input/external-demand/natural-menu-audit/README.md) · [当前英文论文](paper/main.pdf) · [中文报告](research/prospective-audit/中文报告.pdf)

## 教师缓存、实际成本与早期检验

对于以后才公布的量化候选，教师缓存至少要保留多少信息，取决于买方要重现哪个评分、允许多少决策误差，以及写入者当时能否看到候选名单。我们给出隐藏有限候选目录下的存储上下界，在两个公开评测上比较真实文件，并把预报失败、强基线追平和适用条件一并保留。[英文论文](paper/main.pdf) · [中文一页摘要](research/prospective-audit/研究摘要.md) · [中文报告](research/prospective-audit/中文报告.pdf)

对公开 Qwen 量化名单的 16 个新 WikiText 块，预先保存的教师计数规则选对 64/64，免费榜单为 53/64；实测缓存读入更少，耗时仍多约 0.40 秒。若整批只选一份文件，在另抽的 32 块上，冻结规则反而比免费首选多损失 0.01236 nat。一个真实发布还检查首选词一致率：移用其数值门槛后，96 项本地 KL 对比中有 26 项由通过改判失败。[核心表与全部复算入口](research/prospective-audit/selfrun-common-input/REPORT.md) · [真实发布的原始记录](research/prospective-audit/selfrun-common-input/external-demand/sources/grouped-decisions/SOURCE-NOTE.md)

35B 教师的完整原生参考有 12,664,728,820 字节。相同逐行压缩方法下，保留每个原词码为 665,913,799 字节，保留指定原生评分为 371,879,241 字节。16 个先导位置预报节省 42.07%，25,500 个位置实测 44.16%；预报已有压缩输入需读 4 次才值得另行转换，整档同为 4 次。另读原生输入时，预报 35 次、实测 45 次。[完整档案与预测误差](research/prospective-audit/selfrun-common-input/external-demand/native-holdout/whole-archive/RESULTS.md) · [三个外部作业与计费口径](research/prospective-audit/selfrun-common-input/external-demand/native-holdout/halocline-runs/README.md)

另一名发布者的 27B Web 教师参考有 32,640 个位置，原档 16.21 GB，保评分压缩为 580.33 MB。已有 1,059.69 MB 的无损包时，付费抽查直至第 256 行才决定转换，未命中主要预报。按 14 次分开读取，它比等第一次读取后再决定省 470.54 MB，比直接转换多用 8.81 MB。[第二份完整归档和全部对照](research/prospective-audit/selfrun-common-input/external-demand/native-holdout/paid-pilot/RESULTS.md)

在 4B 模型的 383 个固定位置上，一份 917,536 字节的缓存认证了六个候选的全部 15 项分差。对后来才取得的一份同名新权重，预测先入 Git，实测原生分差为 −0.001637626 nat，原缓存点预测相差 0.000000162 nat。公开榜单也已选对赢家。对两个公开来源的 14 项比较，用计数压缩的常规抽样同样全部达到 0.0001 nat 的容差。[后到权重的预报和揭晓](research/prospective-audit/selfrun-common-input/external-demand/native-sufficiency/count-confidence/live/october/README.md) · [压缩采样对照](research/prospective-audit/selfrun-common-input/external-demand/native-sufficiency/count-confidence/CATEGORICAL.md) · [可移植归档工具](research/prospective-audit/selfrun-common-input/external-demand/native-archive/README.md)

从仓库根目录复算论文核心表只需要 Python 标准库。

```powershell
python -I -S -B -X utf8 verify_core_tables.py --tables
```

[完整中文结果](research/prospective-audit/selfrun-common-input/REPORT.md) · [公开数据来源与逐项实验](research/prospective-audit/selfrun-common-input/external-demand/README.md) · [各版评审及修订](research/prospective-audit/版本复盘.md)

## 早期的稀疏头部与量化精度实验

对 Qwen 的两款真实量化文件，在预设的 4、6、8、12、16 位中，16 位是首次能保证选择的一档。12 位时，同一份缓存允许两位候选分别以超过容差的幅度落败；16 位时，严格冠军仍可互换，但只有 static 能保证在最优者的 0.0001 nat/token 以内。这一结论适用于注册的 24 篇文章、96 个位置和经审计的写入实现。它将“能选到足够好的模型”和“能认出第一名”区分开来。[中文报告](research/prospective-audit/中文报告.pdf) · [英文论文](paper/main.pdf) · [可达反例、证明和数据](research/prospective-audit/native/fullword/normalizer/README.md)

在 Pythia 和 Granite 的四个主要面板上，8 位都能保证原先选择，同字节读取一半完整文章则都无法保证；廉价点估计四次均已选对。独立容量检验采用 512 MiB 限额，跨厂商六文件方案在全部 96 篇输入上分词不一致，已在任何前向前登记失败与修订。修订的五文件对照中，两个型号轮流第一，廉价读者八批全选对。渐进认证少读 44.24% 的教师字节，本机实测用时从 22.37 秒增至 41.24 秒。[各项结果和失败记录](research/prospective-audit/README.md) · [早期研究与固定提交](RESEARCH_HISTORY.md) · [逐版审稿复盘](research/prospective-audit/版本复盘.md)

**两种新架构的真实发布决策。** 对 Danube 与 OLMo 各两个公开量化预设，事前固定 LAMBADA 的 96 篇文章、预算及所有预测。四项主任务的廉价评分都选对，8 位都可证明。教师流量从 32.20 MB 降至 16.40 MB，本机用时由 12.60 秒增至 15.26 秒。全部 32 个预先划分的小窗口中只有一次预算内纠错，Danube M 第六窗的真实教师 KL 超额由 0.00286533 降至 0；但真实末词命中也由 9/12 降至 7/12。完整 16 位点读者在主任务和小窗口均已选对。事后用“固定选 i1”作零教师字节对照，四项主任务和全部 32 窗均选中实测 KL 第一。四项主任务与 32 个窗口共享数据，须分别读数。[配对数据和复算](research/prospective-audit/external-tasks/README.md) · [揭晓前锁定的数值预测](research/prospective-audit/external-tasks/predictions.json) · [尾部条件 KL 分解](research/prospective-audit/external-tasks/tail-check.json)

在仓库根目录运行 `python -I -S -B -X utf8 verify_core_tables.py`，可用 Python 标准库核验全部共同输入核心表；用 `--through 34` 可重放历史版 34 张表。加 `--tables` 输出 Markdown。用 `--through 26`、`--through 28`、`--through 30` 或 `--through 32` 可重放对应版本。加 `--available` 会按原编号列出可复核的表和缺失回执。表 27–30 分别给出三对菜单的实测结果、写入器容量界、完整 ttindall 档案的有条件读取成本和同场交叉计时。表 31 按两个来源和两个硬字节上限复算三种写法的翻转及误差。表 32 给出 14 项固定请求的严格判胜数、可保证后悔值小于 0.0001 的放行数，以及同一份新增 383 行实物在三对菜单上的完整区间。表 33 汇列固定六文件目录的 15 对区间与全部 57 个非平凡子集，同时复核运行 255 个构造菜单与 225 组界的参数检查。表 34 对照十月新候选的两份已封存缓存、事先提交的预测和两个零计算基线。

早期前瞻审计另用 Python 和 NumPy 复算。

~~~text
python -B research/prospective-audit/verify.py
~~~

[完整重放说明](research/prospective-audit/REPLAY.md) · [可复用的选题与论文技能](skills/ml-theory-paper/SKILL.md)
