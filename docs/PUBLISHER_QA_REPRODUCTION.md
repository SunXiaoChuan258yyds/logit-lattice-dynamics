# 发布者问答实验的离线复算

在仓库根目录运行下列命令，依赖 Python 和 NumPy。

```powershell
python research/prospective-audit/selfrun-common-input/publisher-qa/replay.py
```

程序从保存的 384 份逐题原始输出恢复答案，按 SQuAD v1.1 的规范化和多金标规则重算 EM、F1，并按第一金标的逐词损失重算首词 NLL、整条 NLL 和每词 NLL。使用同一组 10,000 次配对标题重抽样复核均值和发布者间差值的区间。随后核对两家族、两档预算的菜单选择及 96 个标题与家族组合上的证书行动。脚本只读仓库内的输入和结果。

全词表 KL 的重新计算还需要原始二进制模型输出，完整规模的推理还需要八个固定版本的 GGUF。命令、数值契约、原始文件哈希和下载来源见[实验复现说明](../research/prospective-audit/selfrun-common-input/publisher-qa/README.md)。另见[预注册方案](../research/prospective-audit/selfrun-common-input/publisher-qa/PREREG.md)和[汇总结果](../research/prospective-audit/selfrun-common-input/publisher-qa/OUTCOMES.md)。
