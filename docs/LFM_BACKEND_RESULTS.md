# LFM2 CPU 复验与跨后端选择

原 Vulkan 面板揭晓后，先以标题 SHA 最小的两篇文章检查同模型的两个后端，再在读取完整 CPU 候选排名前提交补充协议。补充协议继续使用相同的 16 份等体积 FFN 升级、F16 教师、Q4 对照和 48 篇文档，要求同时考察四个位置和各文末端的第 512 个词元。两篇诊断使用过三个模型，其结果不计作盲验。[补充协议](LFM_BACKEND_REPLICATION.md) · [初始 Vulkan 面板及独立教师检查](LFM_TRANSFER_SOURCE.md)

预期包括两个独立条件。第一，两后端的真教师排名至少改变一对，并且这对在 CPU 上的 KL 差达到 0.0001 nat/词元。第二，把 Vulkan 胜者部署在 CPU 上，其在四位置面板上的 CPU 后悔值至少为 0.0001。此处各后端的风险都使用自己的 F16 教师和同后端候选；额外的 Transformers 对照提供独立检查。

## 两项预测的结果

两后端的固定面板都选择恢复第 1 层。四个位置合计有 40/120 对改变排序，40 对的 CPU 差值都达到 0.0001，第一项预测命中。Vulkan 选出的第 1 层也是 CPU 的最优层，固定面板上的 CPU 后悔值为零，第二项预测失败。只收录前缀末端 512 时，有 54/120 对反序，其中 53 对的 CPU 差达到阈值。两个固定面板的选择都给出零跨后端后悔值。[完整汇总](../results/lfm-transfer-cpu/cross-backend.json) · [逐对差值、区间和阈值](../results/lfm-transfer-cpu/cross-backend-pairs.csv)

| 统计 | 四个位置，192 行 | 仅位置 512，48 行 |
|---|---:|---:|
| 重采样中两个后端各自的完整教师胜者不同 | 4,589 / 10,000 | 7,755 / 10,000 |
| 每次重选 Vulkan 胜者，再按 CPU 风险计算后悔值的 95% 百分位区间 | [0, 0.037022] | [0, 0.092585] |
| F16 教师的平均 CPU→Vulkan KL | 1.118204 | 1.301488 |
| 两后端 F16 教师 argmax 一致 | 91 / 192 | 22 / 48 |
| F16 教师对真实目标的平均 NLL，CPU / Vulkan | 5.722224 / 5.660685 | 5.832687 / 5.812523 |

CPU 面板的三个上游缓存规模均选第 1 层；在四位置与末端两个面板上，K=512 均有 2 对实质反序，K=8,192 和 K=32,768 均为 0 对。四位置上缓存与同一 CPU 完整教师在重采样中选出不同胜者，按 K 由小到大分别有 339、16、5 次；仅末端分别有 329、28、20 次。四位置 CPU 第 1 层的风险为 0.523446 nat/词元，相对第二名第 0 层的差为 −0.009632，配对整篇区间 [−0.039891, 0.019191]。冻结面板两后端胜者都是同一文件，固定二者后比较会产生退化的零区间，重采样后重新选择则给出表中的区间。[四位置 CPU 选择](../results/lfm-transfer-cpu/selection.json) · [CPU 末位选择](../results/lfm-transfer-cpu/selection-endpoint-512.json) · [独立重算](../results/lfm-transfer-cpu/verification.json)

## 复算

从仓库根目录运行。先按[初始面板说明](LFM_TRANSFER_SOURCE.md)生成 Vulkan 数据。以下前两行可独立建立 CPU 输入和程序目录。同卷已有相同源文件时可用 NTFS 硬链接复用教师和语料。CPU 模型逐一重新量化，跨后端比较程序核对 18 个 GGUF 文件 SHA 和所有上下文。每个模型每行使用完整的 65,536 个词元，报告精度为 FP32，计算完整教师 KL 时使用 binary64。

```powershell
python experiments/lfm_transfer.py fetch --cache build/lfm-transfer-cpu
python experiments/lfm_transfer.py binaries --cache build/lfm-transfer
python experiments/lfm_transfer_collect.py all --cpu --cache build/lfm-transfer-cpu --out results/lfm-transfer-cpu --dll build/lfm-transfer/cpu-bin --quantizer build/lfm-transfer/cpu-bin/llama-quantize.exe
python experiments/lfm_transfer_verify.py --cache build/lfm-transfer-cpu --out results/lfm-transfer-cpu
python experiments/lfm_transfer_bootstrap.py --out results/lfm-transfer-cpu
python experiments/lfm_transfer_bootstrap.py --out results/lfm-transfer-cpu --endpoint
python experiments/lfm_transfer_backend.py
python experiments/transfer_packets.py lfm-cpu
python experiments/transfer_numeric.py lfm-cpu
```

跨后端程序重新读取 36 份原生输出，逐位置核对 SHA，按模型、位置记录两方向 KL、预测目标词元的 NLL、最高概率词元和原始 logit 的最大绝对差。按文档 SHA 升序排列，使用 NumPy PCG64（种子 20261207）共同抽取 10,000 批 48 篇文章，给定候选差、跨后端选择代价和 120 对分差的区间均按整篇抽样计算。选择后的边际百分位区间是描述性的，未作选择校正。[CPU 采集清单](../results/lfm-transfer-cpu/manifest.json) · [CPU 逐行评分](../results/lfm-transfer-cpu/measurements.csv) · [跨后端逐词位结果](../results/lfm-transfer-cpu/cross-backend-rows.csv) · [按模型和位置汇总](../results/lfm-transfer-cpu/cross-backend-by-position.csv)
