# LFM2 与 Qwen 新增资产的移交范围

| 内容 | 本轮位置 | 可核对事项 |
|---|---|---|
| LFM2 固定 Vulkan 图 | `results/lfm-transfer/` | 18 个模型及数值流 SHA、192 行输入、逐行评分、逐对排序、10,000 次整篇重采样和后端诊断 |
| LFM2 CPU 复验 | `results/lfm-transfer-cpu/` | 独立封存的模型、数值流、四位置与末位决策。[CPU 补充协议](LFM_BACKEND_REPLICATION.md) |
| Qwen 外部语料 | `results/rank-public-transfer/` | 固定版本、240 段字节坐标、区段 SHA 和 640 个位置的逐行分数；每个源大文件的 SHA 由发布者提供 |
| 两个 LFM 后端及 Qwen 的随机缓存 | `results/transfer-packets-lfm/`、`results/transfer-packets-lfm-cpu/`、`results/transfer-packets-qwen/` | 32 个种子的分数、选择、物理缓存示例与包长；有限精度核查保存在 `results/transfer-numeric/` |
| 本机大型输入清单 | `results/transfer-assets/local-inputs.csv` | 每份本机权重、原生输出、缓存头、Qwen 原始字节段及元数据的相对路径、字节数和 SHA-256 |

## 上游许可及来源

- Qwen 外部数据集由 jyohukuchan 发布，固定版本的数据卡标注 logits 沿用 Qwen Community License 1.0，原始 WikiText-2 语料标注 CC BY-SA 3.0 / GFDL。原始 FP32 字节段保存在本机个人研究目录。公开复核通过数据集修订号、文件名、字节坐标、局部 SHA 与派生统计完成。源权重另受 Qwen 许可，其商业条件见原文。[发布者固定数据卡](https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits/blob/5294aa9ab94b0956742fc4c6528c21c1c3c08e42/README.md) · [固定模型许可](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/de4b8e4d43b917e7706784d8bb445c9af86a3540/LICENSE) · [区段清单](../results/rank-public-transfer/ranges.csv)
- LFM2-350M GGUF 由 LiquidAI 发布，固定版本指定 LFM Open License v1.0。F16 权重、Q4 基线、独立核对用的原始 safetensors 和本地生成的全词表结果在本机交付。16 个 Q8 FFN 恢复模型可根据量化命令及文件 SHA 重建。WikiText-103 raw 验证集来自 WikiText（Merity 等），许可列为 CC BY-SA 3.0 / GFDL；面板含选中文章的词元上下文和位置。[LiquidAI 固定权重许可](https://huggingface.co/LiquidAI/LFM2-350M-GGUF/blob/8fdc9d526b7ed346b19257551b05816c7912ecc2/LICENSE) · [原始权重](https://huggingface.co/LiquidAI/LFM2-350M/tree/f37d3f5c8c5484bc01dad379a595cf4c68c4e70e) · [WikiText 数据卡](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md)
- llama.cpp b13032 的 CPU 量化器和 CPU/Vulkan 推理运行库来自官方发行包，文件 SHA 可对照采集清单。Windows 二进制和依赖可从原发行包取得；独立核验使用 LiquidAI 模型的 Transformers 实现。[官方二进制](https://github.com/ggml-org/llama.cpp/releases/tag/b13032) · [llama.cpp 源许可](https://github.com/ggml-org/llama.cpp/blob/b13032/LICENSE) · [独立教师检查](../results/lfm-transfer/reference-hf.json)

## 本机数值输入

核查或迁移时保持下列相对路径，先核验文件大小和 SHA。实际清单含 307 份文件，合计 6,364,578,182 逻辑字节；同一硬链接的不同路径分别计数。CPU 复验复用了已有 GGUF 教师和 parquet 的硬链接。清单自身的 SHA-256 为 `1a66b3869deca56fadd2d373ab26d42601e54ce105768d6abb32410173c4fee3`。[逐文件清单](../results/transfer-assets/local-inputs.csv) · [按资产类别汇总](../results/transfer-assets/inventory.json)

| 本机目录 | 对应文件 |
|---|---|
| `build/lfm-transfer/`、`build/lfm-transfer-cpu/` | 每套 `teacher-logits.npy`、`base-logits.npy`、`upgrade-00.npy` 至 `upgrade-15.npy`，两套共 1,811,943,936 字节，每套另有三个缓存头 |
| `build/lfm-transfer/hf-original/` | 固定的 LiquidAI 原始权重 708,984,464 字节、配置和分词器、独立单前缀八行 FP32 参考 |
| `build/qwen-public-transfer/ranges/` | 每组八行，240 段、每段 7,946,240 字节，原始数值共 1,907,097,600 字节 |
| `build/qwen-public-transfer/metadata/` | 发布者清单、词表及核验输入对齐的词元列表 |
| `build/lfm-transfer/source-terms/` | 两个模型、Qwen 外部数据、WikiText 及 llama.cpp 的固定版本许可与数据卡。[来源和原件 SHA](../results/transfer-assets/source-terms.json) |

下列命令在所有数值数据齐备后重算完整清单。公开审阅包选取 `results/`、`experiments/` 和 `docs/` 内的本轮条目；本地个人交付按清单追加大型文件。从上游再下载或重新分发时保留适用的许可与署名。本清单仅涉及本轮新增输入，历史发行包有各自的独立校验收据。

```powershell
python experiments/transfer_asset_manifest.py --fetch-terms
python experiments/transfer_asset_manifest.py
```

后续变长文件试验另取 Qwen 的 60 个字节区段，共 476,774,400 字节，存放于 `build/qwen-variable-holdout/ranges/`。此前 307 条输入的清单仍可按原摘要复算，本项单独记载新增的 160 个位置和各段 SHA。原始区段遵循同一份 Qwen 数据卡许可，三种种子 0 概率包、逐行计数、抽样结果和独立重放记录均列在相应的变长试验结果目录。[新增字节区段](../results/variable-rate-holdout-source/ranges.csv) · [新增源验证](../results/variable-rate-holdout-source/source-verification.json) · [四面板变长包](VARIABLE_RATE.md)
