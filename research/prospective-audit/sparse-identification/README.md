# 在相同 qeval 字节下，任一选择的最坏损失

八个已观测教师上，qeval 点估计所选文件的超额均在事前确定的 0.0001 nat/位置以内。下表改问，使用者面对完全相同的稀疏字节，能为哪些可能的教师同时作出保证。每个面板包括 48 个位置、三个实际量化文件。表中各数为最坏超额的下界，单位为 nat/位置，向下保留五位小数。零表示构造未提供正下界。

| 检查点 / 文本 | 仅置乱，确定选择 | 仅置乱，随机选择 | 置乱并校准归一化，确定选择 | 置乱并校准归一化，随机选择 |
|---|---:|---:|---:|---:|
| smol135/lambada | 0.01439 | 0.01377 | 0.20189 | 0.11997 |
| smol135/wiki | 0.00245 | 0.00214 | 0.04803 | 0.03383 |
| smol360/lambada | 0.00000 | 0.00000 | 0.07128 | 0.05143 |
| smol360/wiki | 0.00327 | 0.00182 | 0.03145 | 0.02573 |
| qwen05/lambada | 0.00000 | 0.00000 | 0.10944 | 0.06366 |
| qwen05/wiki | 0.00000 | 0.00000 | 0.02804 | 0.01848 |
| lfm350/lambada | 0.00000 | 0.00000 | 0.19991 | 0.14153 |
| lfm350/wiki | 0.07074 | 0.03979 | 0.26477 | 0.16258 |

保持每个真实候选的全部 logits 固定。为了让文件 A 比 B 差，将可移动的较大教师尾部 logits 分配给 \(\log q_B-\log q_A\) 较大的坐标。第一轮只置乱。第二轮允许尾部统一平移至多 0.00025 logit，另冻结与第 128 大原始 logit 相差不足 0.001 的所有坐标。每个候选输入以 binary32 实际存储，随后用原单线程 PyTorch 2.6.0+cpu / qeval 写入器重新生成 128 个 int64 索引、128 个 FP32 对数概率、1 个 FP32 尾部质量；只有全部 1,540 字节匹配才接受。各行逐次校验失败可退回原教师。两种搜索各自保留，第二轮利用了第一轮的失败，均在跨发行者试验的原始真实结果揭晓之后进行。

对每个有序对构造一个可行教师面板，三个文件合计六个面板。每个面板中的三个交叉熵用向外数值界比较；教师熵在遗憾差里相消。若每个文件在至少一个面板上超出容差，确定性选择就无法保证达标。为了排除随机选择，发布同一组对手权重。每个文件对该先验的期望超额都超容差，则任何文件彩票至少有一个教师使其期望超额超容差。原矩阵及明确权重见两个 JSON。数值见证限定在各行可独立变化的观测模型中。全文对固定真实输出头的单独检验另计。[精确置乱的事后登记](PROTOCOL.md) · [后续可证伪检验](NORMALIZER-TEST.md) · [独立复算](independent.md)

从仓库根目录复核已保存的有理混合与逐行损失界：

~~~powershell
python -B research/prospective-audit/sparse-identification/sparse_replay.py
python -B research/prospective-audit/sparse-identification/normalizer_replay.py normalizer.json
~~~

完整私包还包含原始数组、qeval 源码和运行环境。其工作布局中，可直接重新写出替代教师字节。将以下命令的输出文件指定为新路径：

~~~powershell
& ../qeval-env/Scripts/python.exe -B research/prospective-audit/sparse-identification/collisions.py --work ../publisher-transfer --qeval-source ../prospective-corpus/qeval-source.py --out witness-repeat.json
& ../qeval-env/Scripts/python.exe -B research/prospective-audit/sparse-identification/restore_normalizer.py --work ../publisher-transfer --qeval-source ../prospective-corpus/qeval-source.py --out normalizer-repeat.json
~~~

**固定真实输出头的一条反证。** Smol135/LAMBADA 源行 53 的六个替代世界中，第一份能发出完全相同的 qeval 字节。用实际输出矩阵加自由公共偏移，真实行在全部 49,152 词元上的一致拟合误差严格小于 0.007909 logit。这一替代行仅在预定步距 48 抽出的 1,024 个词元上，任何拟合的误差已经严格大于 0.90306 logit。用 dyadic 矩阵接受或拒绝近似左逆的提案，最终不等式采用整数和有理数精确计算。这个分离只排除该份替代行，不能断言没有别的同头反例。[证书](head-distance.json) · [重算代码](head_distance.py)

**后发目录预测。** 在开放真实教师评分前，预报冻结在 Git 提交 \`9003698d1efad5874721f7004390614cb9b27ecc\`。新的 Qwen 四文件主目录重写12类世界，确定性下界为 0.05056248，随机下界为 0.03556149；GPT-2 五份文件的20类世界给出 0.03846048 和 0.03100500。上述八位小数均向下截断，单位为 nat/位置。还原完整私包后，给同一恢复命令加 \`--late\` 并传 \`--work ../chronological-release\` 即可重新发射字节。库内小证据可用 \`python -B research/prospective-audit/sparse-identification/normalizer_replay.py late.json\` 复核。[预先登记](NORMALIZER-TEST.md) · [逐行见证和对手权重](late.json)
