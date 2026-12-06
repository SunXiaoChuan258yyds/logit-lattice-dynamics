# 按剩余概率质量分配整批采样字节

比较三种可实际随机访问的文件。每种都用同一组教师位置、相同的 256 个向下舍入 FP16 概率和恰好每位置平均 3,076 字节的总预算。前两组 LFM2 和 Qwen 的原 640 位置属于探索性对照。Qwen 后续 160 个位置来自同一批文章中互不重叠的词元块，另有锁定协议。[新样本协议](VARIABLE_RATE_PROTOCOL.md) · [原有固定头方法](../experiments/adaptive_head.py)

## 观察与独立留出结果

新取的 Qwen 160 个位置有一对候选。按残余质量分配后，条件标准差为 0.000008540 nat/词元；与定长包及支付同一目录费用的均分包相比，分别降低 **65.15%** 和 **65.20%**，两项都超过预注册的 25%。三种包都在 32 个种子上选择了 XeStrata（A）。新面板的真实 A−B 风险差为 −0.004236128，原 640 位置的同一差值为 +0.003242418；两个面板来自相同十篇文档的不同位置。[新样本来源及 60 段 SHA](../results/variable-rate-holdout-source/source-verification.json) · [盲测真实分差与解析方差](../results/variable-rate-qwen-holdout/pairs.csv) · [盲测 32 种子结果](../results/variable-rate-qwen-holdout/seeds.csv)

表内误差单位为 $10^{-6}$ nat/词元。多候选面板对 120 对候选先平均方差再开方。实测 RMSE 对 32 个种子和全部候选对等权。

| 面板 | 条件 RMS：定长 / 均分 / 按质量 | 32 种子 RMSE：定长 / 均分 / 按质量 | 按质量分配的最小 / 中位 / 最大抽数 | 最大 10% 行所占残余质量 |
|---|---:|---:|---:|---:|
| LFM2 Vulkan，192 行（探索） | 245.006 / 245.246 / 191.373 | 254.262 / 254.629 / 204.761 | 3 / 805 / 3,387 | 27.76% |
| LFM2 CPU，192 行（探索） | 105.551 / 105.654 / 81.062 | 109.887 / 109.723 / 83.252 | 4 / 819 / 4,043 | 27.77% |
| Qwen，原 640 行（探索） | 19.286 / 19.311 / 4.592 | 16.419 / 16.615 / 4.974 | 3 / 41 / 19,014 | 79.41% |
| Qwen，新 160 行（预注册） | 24.507 / 24.539 / 8.540 | 31.102 / 31.143 / 8.163 | 5 / 51.5 / 9,571 | 70.24% |

新面板每种完整文件为 492,160 字节。三个包的头部共 245,760 字节。固定格式容纳 61,600 个四字节 ID；两个索引格式先付 644 字节后，分别容纳 61,439 个 ID，均无对齐填充。条件标准差的第二种算法逐个词元求标量方差，和协方差实现相差至多 $1.02\times10^{-20}$。原教师与整数网格的实测分差偏差绝对值为 $1.33\times10^{-12}$。从实际种子 0 文件打乱行序读取，复算的三组平均得分均与原表逐值相同。[费用与分配](../results/variable-rate-qwen-holdout/summary.json) · [独立磁盘重放](../results/variable-rate-qwen-holdout/replay.json) · [数值误差许可](../results/variable-rate-qwen-holdout/numerical.json)

在 LFM2 的两个后端，改变分配分别减少约 22% 和 23% 的条件 RMS；包含目录开销的均分对照与无目录的固定对照很接近。原 640 行 Qwen 的条件 RMS 降低约 76%。这三组结果为已见面板的实测对照，新的 160 行单独检验了事前阈值。[LFM2 Vulkan](../results/variable-rate-lfm/summary.json) · [LFM2 CPU](../results/variable-rate-lfm-cpu/summary.json) · [原 Qwen 640 行](../results/variable-rate-qwen/summary.json)

## 可部署格式

外部共享版本 `fixed-head-iid-v1`、行顺序、行数、各行词表和所选编码模式。三种模式共同使用该输入清单。固定头部大小 $K=256$，词表小于 256 时保留全部词元。ID 宽度在词表大小不超过 65,536 时为 2 字节，超过时为 4 字节。位置相同的未来候选直接复用同一个包。包内每行依次写入头部 ID、binary16 头部质量和残余采样 ID，各字段均为小端。头 ID 按教师整数质量降序排列，相等时取较小 ID。整数网格总质量为 $G=2^{52}$，从直接计算的 binary64 概率向下取整后，在最大项上补足总质量。设行 $i$ 的整数目标为 $g_i$，向下 FP16 舍入的稀疏头为 $h_i$，剩余质量为 $t_i=1-\sum_j h_{ij}$。读端可以从头部准确还原 $t_i$。

尾部 ID 独立采自 $(g_i/G-h_i)/t_i$。头词元上因舍入形成的正残余也可以被采到。用整数分布函数和有界 PCG64 抽样。若 $t_i=0$，写入规范占位 ID 0，其读出权重为零。三种模式在每一行和每一种子使用相同随机子流；样本数不同的一对模式共享前面的抽样。不同种子的生成结果逐一序列化并从文件读回。独立均匀整数模型下计算条件方差，PCG64 的 32 次实际观测另行报告。

| 模式 | 行定位与分配 |
|---|---|
| 定长 FP16 | 第 $i$ 行起于 $3076i$。在行内写入头部后，余下的完整 ID 位置均用于采样。 |
| 带目录、均分 | 先扣除 $4(N+1)$ 字节的 uint32 绝对字节偏移表，每行先给一个采样，再把剩余完整 ID 尽量平均分配，余数优先给行号较小的行。 |
| 带目录、按质量分配 | 支付同样的目录开销，每行先给一个采样。若余下有 $M$ 个完整 ID，第 $i$ 行再得 $\lfloor M t_i/\sum_jt_j\rfloor$ 个；据余数从大到小补齐，平局取行号较小者。 |

三个真实面板与盲测面板各自内部的 ID 宽度一致。混合宽度的通用读端从共享的逐行词表确定 ID 宽度。编码器按各宽度的实际字节成本分配下界后的余量，再按余数分配能够放入的完整 ID。全零质量统一退回均分。索引第一项指向目录末尾，末项指向最后一行结尾，多出的对齐字节置零。文件超过 uint32 可寻址范围、索引越界、无效坐标、重复的头坐标、超单位头质量及非零填充均会被拒绝。[格式实现](../experiments/variable_rate_format.py) · [边界与损坏文件测试](../tests/variable_rate.py)

## 方差、偏差与复算

对候选 A 和 B 的负对数概率差 $d_i$，每行样本数为 $L_i$ 时，整批等权平均差的条件方差为

$$
\frac{1}{N^2}\sum_i\frac{t_i^2}{L_i}
\operatorname{Var}_{(g_i/G-h_i)/t_i}(d_i).
$$

以完整整数残余分布逐词求方差，运算使用 binary64。多候选面板的汇总量是所有不同候选对的方差先平均再开平方。每对另外列出有限样本真分差、种子 0 的估计、对原始教师的网格偏差、解析条件方差和实测 32 种子 RMSE。各候选风险的排序用原始全词表教师；记录文件采用交叉熵，做差时公共的教师熵抵消。外向误差核对分别控制从原生 logits 到网格的 TV、候选对数归一化和正项加权求和。方差由真实整数概率律计算，其最后若干位受 binary64 归约影响。[评分与重放](../experiments/variable_rate.py) · [对数归一化的数值核查](../experiments/adaptive_head_numerics.py)

写端需要两遍教师数据。第一遍只保存各行质量和词表，第二遍写出头和样本。候选分数在这些完整包写好后才进入程序。实际测试给每种模式、每种种子都写出完整文件，评分后保留各模式种子 0 的归档。独立 `--replay-only` 不需编码器原先在内存中的状态，按打乱的行序由目录寻址，再用候选的原始全词表输出重新计算。每个面板的 `replay.json` 单列各模式的随机读盘时间和候选加权算术时间；完整重放总耗时还含候选读取和归一化。跨面板比较须同时考虑行数、词表宽度和候选数。

```powershell
python tests/variable_rate.py
python experiments/variable_rate.py lfm
python experiments/variable_rate.py lfm-cpu
python experiments/variable_rate.py qwen
python experiments/variable_rate.py qwen-holdout
python experiments/variable_rate.py lfm --replay-only
python experiments/variable_rate.py lfm-cpu --replay-only
python experiments/variable_rate.py qwen --replay-only
python experiments/variable_rate.py qwen-holdout --replay-only
```

结果目录 `results/variable-rate-<面板>/` 中的 `rows.csv` 记录各行的整数质量、三种采样数和数值许可，`pairs.csv` 记录所有候选对，`seeds.csv` 给出每种子的所有候选交叉熵以及胜者。`summary.json` 列出分项费用、最大和中位采样数、残余质量集中度和用时；`numerical.json` 给出对原始教师成对分差的数值许可。这里的字节数对应实际发布的种子 0 文件，三个编解码器共享公开的位置/词表清单。验证用统计表不参与抽样、解码或决策。

## 分层残余采样的同机制对照

这项比较在看过 IID 留出结果后提出。三个编码器仍使用原先的头部质量、行样本数和完整文件预算。抽样时，设一行剩余整数总质量为 $T_i$，实际抽数为 $L_i$。对第 $j$ 层（$j=0,\ldots,L_i-1$），独立生成均匀整数 $U_j\in\{0,\ldots,T_i-1\}$，把 $\lfloor(jT_i+U_j)/L_i\rfloor$ 交给同一个按词表 ID 顺序排列的残余分布函数。$T_i=0$ 的行贡献为零。不同抽数对应不同的分层边界。固定、带目录均分和按质量分配共用同一行和种子的整数源。

设 $C_{iv}$ 是第 $v$ 个词元的累积残余整数质量。第 $j$ 层给该词元的概率等于两个半开区间 $[jT_i,(j+1)T_i)$ 与 $[L_i C_{i,v-1},L_i C_{iv})$ 交长除以 $T_i$。逐词位按该分布重新求每层的条件方差，最后计算 $N^{-2}\sum_i (t_i/L_i)^2\sum_j\operatorname{Var}_{ij}(d_i)$。这与前述 IID 方差采用不同的条件分布。Qwen 的单对候选另以任意精度整数的起止点逐层重新定位，独立重算其标量方差。程序为三个格式实际序列化 32 个种子，保留种子 0 文件，所有词位、候选对和格式的条件方差保存在 `row-pair-variances.npz`。[交长和方差算法](../experiments/variable_rate_strata.py)

| 同分层比较，单位为 $10^{-6}$ nat/词元 | 条件 RMS：定长 / 带目录均分 / 按质量 | 32 种子 RMSE：定长 / 带目录均分 / 按质量 | 按质量相对定长的条件 RMS 降幅 |
|---|---:|---:|---:|
| LFM2 CPU，192 行、120 对 | 87.811 / 87.939 / 63.109 | 85.968 / 86.512 / 62.029 | 28.13% |
| Qwen 留出，160 行、1 对 | 22.649 / 22.818 / 6.386 | 23.735 / 20.540 / 5.327 | 71.80% |

每组的三种分层包在全部 32 个种子都选择同一真实胜者。Qwen 留出组的逐层标量算法复核三种 SD，和协方差实现的最大绝对差为 $1.36\times10^{-20}$，独立随机读盘在两面板上均逐值重现种子 0 平均分。LFM CPU 的定长分层包与早先该面板的 fixed16 分层包逐字节相同。[CPU 分层逐行方差](../results/variable-rate-strata-lfm-cpu/row-pair-variances.npz) · [CPU 成对和种子误差](../results/variable-rate-strata-lfm-cpu/pairs.csv) · [Qwen 分层逐行方差](../results/variable-rate-strata-qwen-holdout/row-pair-variances.npz) · [Qwen 各种子](../results/variable-rate-strata-qwen-holdout/seeds.csv) · [独立方差与读盘收据](../results/variable-rate-strata-qwen-holdout/replay.json)

```powershell
python experiments/variable_rate.py lfm-cpu --stratified
python experiments/variable_rate.py lfm-cpu --stratified --replay-only
python experiments/variable_rate.py qwen-holdout --stratified
python experiments/variable_rate.py qwen-holdout --stratified --replay-only
```

The additional retrospective check on the original 640 Qwen positions also uses one integer-stratified sampler for both allocations. The fixed, offset-charged equal and mass-based gap standard deviations are 17.674, 17.632, 2.958 micro-nats. These positions had already informed the allocation study. [Per-position conditional variances and serialized samples](../results/variable-rate-strata-qwen/)
