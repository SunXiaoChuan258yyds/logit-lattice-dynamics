# 多高精度的教师缓存足以证明量化模型选得可靠？

对 Qwen 的两款真实量化文件，在预设的 4、6、8、12、16 位中，16 位是首次能保证选择的一档。12 位时，同一份缓存允许两位候选分别以超过容差的幅度落败；16 位时，严格冠军仍可互换，但只有 static 能保证在最优者的 0.0001 nat/token 以内。这一结论适用于注册的 24 篇文章、96 个位置和经审计的写入实现。它将“能选到足够好的模型”和“能认出第一名”区分开来。[中文报告](research/prospective-audit/中文报告.pdf) · [英文论文](paper/main.pdf) · [可达反例、证明和数据](research/prospective-audit/native/fullword/normalizer/README.md)

在 Pythia 和 Granite 的四个主要面板上，8 位都能保证原先选择，同字节读取一半完整文章则都无法保证；廉价点估计四次均已选对。独立容量检验采用 512 MiB 限额，跨厂商六文件方案在全部 96 篇输入上分词不一致，已在任何前向前登记失败与修订。修订的五文件对照中，两个型号轮流第一，廉价读者八批全选对。渐进认证少读 44.24% 的教师字节，本机实测用时从 22.37 秒增至 41.24 秒。[各项结果和失败记录](research/prospective-audit/README.md) · [早期研究与固定提交](RESEARCH_HISTORY.md) · [逐版审稿复盘](research/prospective-audit/版本复盘.md)

在仓库根目录，用 Python 和 NumPy 复算核心结果。

~~~text
python -B research/prospective-audit/verify.py
~~~

[完整重放说明](research/prospective-audit/REPLAY.md) · [可复用的选题与论文技能](skills/ml-theory-paper/SKILL.md)
