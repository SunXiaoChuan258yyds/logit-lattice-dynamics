# 量化评测应该保留哪些教师输出？

同一份教师输出可以用来算全词表 KL、只算活跃词元的原生 KLD，或把头部以外的词元合成一类。三种分数对缓存的要求不同。固定原生评分程序后，把不会参与评分的词码改写成零，并保留目标词及首个最大值，可以让后来发布的候选复现原来的评分。Qwen3.5-4B 的 64 个预选位置实测占 1.54 MB，同一压缩器保留每个原词码需 2.62 MB。一次正式命令行核验覆盖了完整文本段的 383 个位置，两份文件产生相同的 35 行评分。[中文报告](research/prospective-audit/中文报告.pdf) · [英文论文](paper/main.pdf) · [压缩和还原工具](research/prospective-audit/selfrun-common-input/external-demand/native-archive/README.md)

六份另外的公开档案在留出位置上每次读取少用 16.6% 至 53.3% 的字节。由四个短文本块预测已有完整压缩包能否在四次使用后收回转换成本，只判对三库。未来使用次数、是否共享一次读取，以及原有文件格式都会改变结论。理论方面，在与真实档案相同的词表宽度下，若要求对任意后来到达的两个数值候选控制最坏超额损失，即使每行的候选 logit 极差小于 71，确定性写入的固定存储量须超过每个词表坐标 9.39 位。在包含全部有界反例的同一类上，使用私有随机数写入时，每个坐标 2.901 位就足以让每个事前固定候选对的期望超额低于 0.0001 nat，所用评估长度是 147,838 个位置。[事前预测和实测](research/prospective-audit/selfrun-common-input/external-demand/native-holdout/RESULTS.md) · [定理及适用条件](research/prospective-audit/selfrun-common-input/external-demand/native-sufficiency/README.md)

从仓库根目录复算论文核心表只需要 Python 标准库。

```powershell
python -I -S -B -X utf8 verify_core_tables.py --tables
```

[完整中文结果](research/prospective-audit/selfrun-common-input/REPORT.md) · [公开数据来源与逐项实验](research/prospective-audit/selfrun-common-input/external-demand/README.md) · [各版评审及修订](research/prospective-audit/版本复盘.md)

## 早期的稀疏头部与量化精度实验

对 Qwen 的两款真实量化文件，在预设的 4、6、8、12、16 位中，16 位是首次能保证选择的一档。12 位时，同一份缓存允许两位候选分别以超过容差的幅度落败；16 位时，严格冠军仍可互换，但只有 static 能保证在最优者的 0.0001 nat/token 以内。这一结论适用于注册的 24 篇文章、96 个位置和经审计的写入实现。它将“能选到足够好的模型”和“能认出第一名”区分开来。[中文报告](research/prospective-audit/中文报告.pdf) · [英文论文](paper/main.pdf) · [可达反例、证明和数据](research/prospective-audit/native/fullword/normalizer/README.md)

在 Pythia 和 Granite 的四个主要面板上，8 位都能保证原先选择，同字节读取一半完整文章则都无法保证；廉价点估计四次均已选对。独立容量检验采用 512 MiB 限额，跨厂商六文件方案在全部 96 篇输入上分词不一致，已在任何前向前登记失败与修订。修订的五文件对照中，两个型号轮流第一，廉价读者八批全选对。渐进认证少读 44.24% 的教师字节，本机实测用时从 22.37 秒增至 41.24 秒。[各项结果和失败记录](research/prospective-audit/README.md) · [早期研究与固定提交](RESEARCH_HISTORY.md) · [逐版审稿复盘](research/prospective-audit/版本复盘.md)

**两种新架构的真实发布决策。** 对 Danube 与 OLMo 各两个公开量化预设，事前固定 LAMBADA 的 96 篇文章、预算及所有预测。四项主任务的廉价评分都选对，8 位都可证明。教师流量从 32.20 MB 降至 16.40 MB，本机用时由 12.60 秒增至 15.26 秒。全部 32 个预先划分的小窗口中只有一次预算内纠错，Danube M 第六窗的真实教师 KL 超额由 0.00286533 降至 0；但真实末词命中也由 9/12 降至 7/12。完整 16 位点读者在主任务和小窗口均已选对。事后用“固定选 i1”作零教师字节对照，四项主任务和全部 32 窗均选中实测 KL 第一。四项主任务与 32 个窗口共享数据，须分别读数。[配对数据和复算](research/prospective-audit/external-tasks/README.md) · [揭晓前锁定的数值预测](research/prospective-audit/external-tasks/predictions.json) · [尾部条件 KL 分解](research/prospective-audit/external-tasks/tail-check.json)

在仓库根目录运行 `python -I -S -B -X utf8 verify_core_tables.py`，可用 Python 标准库核验 34 张共同输入核心表。加 `--tables` 输出 Markdown。用 `--through 26`、`--through 28`、`--through 30` 或 `--through 32` 可重放对应版本。加 `--available` 会按原编号列出可复核的表和缺失回执。表 27–30 分别给出三对菜单的实测结果、写入器容量界、完整 ttindall 档案的有条件读取成本和同场交叉计时。表 31 按两个来源和两个硬字节上限复算三种写法的翻转及误差。表 32 给出 14 项固定请求的严格判胜数、可保证后悔值小于 0.0001 的放行数，以及同一份新增 383 行实物在三对菜单上的完整区间。表 33 汇列固定六文件目录的 15 对区间与全部 57 个非平凡子集，同时复核运行 255 个构造菜单与 225 组界的参数检查。表 34 对照十月新候选的两份已封存缓存、事先提交的预测和两个零计算基线。

早期前瞻审计另用 Python 和 NumPy 复算。

~~~text
python -B research/prospective-audit/verify.py
~~~

[完整重放说明](research/prospective-audit/REPLAY.md) · [可复用的选题与论文技能](skills/ml-theory-paper/SKILL.md)
