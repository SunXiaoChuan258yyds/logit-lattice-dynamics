# 多高精度的教师缓存足以证明量化模型选得可靠？

对 Qwen 的两款真实量化文件，在预设的 4、6、8、12、16 位中，16 位是首次能保证选择的一档。12 位时，同一份缓存允许两位候选分别以超过容差的幅度落败；16 位时，严格冠军仍可互换，但只有 static 能保证在最优者的 0.0001 nat/token 以内。这一结论适用于注册的 24 篇文章、96 个位置和经审计的写入实现。它将“能选到足够好的模型”和“能认出第一名”区分开来。[中文报告](research/prospective-audit/中文报告.pdf) · [英文论文](paper/main.pdf) · [可达反例、证明和数据](research/prospective-audit/native/fullword/normalizer/README.md)

在 Pythia 和 Granite 的四个主要面板上，8 位都能保证原先选择，同字节读取一半完整文章则都无法保证；廉价点估计四次均已选对。独立容量检验采用 512 MiB 限额，跨厂商六文件方案在全部 96 篇输入上分词不一致，已在任何前向前登记失败与修订。修订的五文件对照中，两个型号轮流第一，廉价读者八批全选对。渐进认证少读 44.24% 的教师字节，本机实测用时从 22.37 秒增至 41.24 秒。[各项结果和失败记录](research/prospective-audit/README.md) · [早期研究与固定提交](RESEARCH_HISTORY.md) · [逐版审稿复盘](research/prospective-audit/版本复盘.md)

**两种新架构的真实发布决策。** 对 Danube 与 OLMo 各两个公开量化预设，事前固定 LAMBADA 的 96 篇文章、预算及所有预测。四项主任务的廉价评分都选对，8 位都可证明。教师流量从 32.20 MB 降至 16.40 MB，本机用时由 12.60 秒增至 15.26 秒。全部 32 个预先划分的小窗口中只有一次预算内纠错，Danube M 第六窗的真实教师 KL 超额由 0.00286533 降至 0；但真实末词命中也由 9/12 降至 7/12。完整 16 位点读者在主任务和小窗口均已选对。事后用“固定选 i1”作零教师字节对照，四项主任务和全部 32 窗均选中实测 KL 第一。四项主任务与 32 个窗口共享数据，须分别读数。[配对数据和复算](research/prospective-audit/external-tasks/README.md) · [揭晓前锁定的数值预测](research/prospective-audit/external-tasks/predictions.json) · [尾部条件 KL 分解](research/prospective-audit/external-tasks/tail-check.json)

在仓库根目录，用 Python 和 NumPy 复算核心结果。

~~~text
python -B research/prospective-audit/verify.py
~~~

[完整重放说明](research/prospective-audit/REPLAY.md) · [可复用的选题与论文技能](skills/ml-theory-paper/SKILL.md)
