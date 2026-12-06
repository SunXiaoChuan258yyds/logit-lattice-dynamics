# LFM2 等体积 FFN 恢复实验

部署时持有同一量化模型，额外预算只够提高一层 FFN 的精度。这里把 16 种可部署文件全部生成，在固定的 48 篇文章上保存原生下一词元 logits。完整 Q4 模型另作对照。实验选择与判据见[预注册](RANK_TRANSFER_PROTOCOL.md)。

## 模型与文件核对

教师为 LiquidAI 发布的 LFM2-350M F16 GGUF，文件为 711,482,304 字节，词表 65,536，隐藏维数 1,024，FFN 维数 4,608。模型有 16 个 block，其中编号 2、5、8、10、12、14 使用注意力，其余使用短卷积。每层的门控、升维和降维矩阵各有 4,718,592 个系数。[官方 GGUF](https://huggingface.co/LiquidAI/LFM2-350M-GGUF/tree/8fdc9d526b7ed346b19257551b05816c7912ecc2) · [该版本架构实现](https://github.com/ggml-org/llama.cpp/blob/b13032/src/models/lfm2.cpp)

使用 llama.cpp b13032 的 Windows CPU 量化器，参数为 `Q4_0 4`。生成的基线为 219,306,944 字节，含 92 张 Q4_0、55 张 F32 张量和 1 张 Q6_K 的共享输入嵌入与读出矩阵。对每个 block 从同一 F16 文件重新量化，只覆盖该层三张 FFN 权重的目标类型为 Q8_0。每个候选有 226,384,832 字节，比基线增加 7,077,888 字节，相对教师节省 485,097,472 字节（68.1812%）。比较器检查 148 个张量的名称和形状，逐张比较其余 145 张的类型和原始载荷 SHA-256，并核对分词器及共享读出矩阵。完整文件 SHA、命令和三个改动张量的 SHA 均列在清单中。[官方二进制发行版](https://github.com/ggml-org/llama.cpp/releases/tag/b13032) · [清单](../results/lfm-transfer/manifest.json) · [教师和基线的逐张量清单](../results/lfm-transfer/tensor-inventory.json)

## 文档与推理

WikiText-103 raw 验证集共 60 篇，官方教师分词且不增添 BOS 后，60 篇均至少有 513 个词元。沿用项目此前的文章切分方法，以标题 UTF-8 字节的 SHA-256 升序选前 48 篇，保留第 128、256、384、512 个前缀预测位置，记录其后一个目标词元和全部上下文。文档各有四行，集合共 192 行。输入 parquet 为 657,209 字节，SHA-256 为 `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c`。[固定版本语料](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1) · [逐行输入](../results/lfm-transfer/panel.json)

所有推理均用 b13032 Windows Vulkan 发行版、NVIDIA GeForce RTX 4060 Laptop GPU、驱动 561.00、相同的 causal 图。每篇开始前清除 KV 和短卷积状态，将 512 个词元同批送入，只在四个前缀末尾请求输出。在 `embeddings=False` 的图上通过 `llama_get_logits_ith` 直接复制全部 65,536 个 FP32 logits。各模型的数字归档都是 192 × 65,536、little-endian FP32、C 顺序的 NumPy 数组。每份文件 50,331,776 字节，18 份合计 905,971,968 字节。跨驱动和后端的浮点归约可能不同，归档 SHA 绑定本次生效的后端。[LFM2 输出图](https://github.com/ggml-org/llama.cpp/blob/b13032/src/models/lfm2.cpp#L219-L226) · [推理代码](../experiments/lfm_transfer.py) · [采集校验](../experiments/lfm_transfer_collect.py)

合成的 512 词元序列上，两次运行的四个输出完全相同。修改第 128 个词元之后的后缀，第 128 个位置的输出仍逐位相同。分别运行嵌入输出图，再用 CPU GGML 的教师 F16 读出矩阵重放时，最大绝对差为 0.027585745 logits。所有正式评分使用分发的原生全词表输出。

## 复现

从仓库根目录，在 64 位 Windows Python 环境运行以下 PowerShell 命令。采集环境为 Python 3.10.10、NumPy 2.2.6、PyArrow 24.0.0。代码核对官方模型、数据和压缩包 SHA，量化器使用 CPU，推理选择名字包含 RTX 4060 的 Vulkan 设备。每个候选采集完成后只保留其权重 SHA 与算得的 logits；需要权重时可用清单中的命令再生。

```powershell
python experiments/lfm_transfer.py fetch
python experiments/lfm_transfer.py binaries
python experiments/lfm_transfer.py synthetic
python experiments/lfm_transfer_collect.py all --quantizer build/lfm-transfer/cpu-bin/llama-quantize.exe
```

`build/lfm-transfer/` 下的 `teacher-logits.npy` 是 F16 教师，`base-logits.npy` 是 Q4 基线，`upgrade-00.npy` 到 `upgrade-15.npy` 对应候选。每个模型的 `logits.sha256` 覆盖整个 NPY 文件，`logits.payload_sha256` 仅覆盖数值载荷。重新评分可单独运行以下命令。它核对每个数值载荷的 SHA，再写出每行的 binary64 全教师 KL、三个缓存大小的源实现顺序 FP32 分数、零截断前原值以及教师自己的 floor。它同时归档三个缓存各自的选中词元与 BF16 对数概率，并输出两列数组的字节 SHA。源使用 MLX，本次使用 NumPy 实现源算法的归约顺序和 dtype，边界并列和底层归约与 MLX 后端可能有差异。[逐行分数](../results/lfm-transfer/measurements.csv) · [缓存头收据](../results/lfm-transfer/teacher-topk.json) · [计分语义](RANK_CONSUMER.md)

```powershell
python experiments/lfm_transfer_collect.py score
python experiments/lfm_transfer_verify.py
python experiments/lfm_transfer_bootstrap.py
python experiments/lfm_transfer_bootstrap.py --endpoint
```

按标题 SHA 从小到大排列 48 篇，每次用 PCG64（种子 20261207）有放回抽取 48 篇，同一抽样索引用于四个位置、全部模型及全部评分方式。10,000 次重采样在整篇层级计算百分位区间。固定面板中，第 1 层在完整教师和三个缓存规模下均胜出，选择后悔值均为零。第 1 层相对真值第二名第 3 层的平均 KL 差为 −0.0423754，整篇重采样 95% 区间为 [−0.1056481, 0.0192894]。该区间使用数据选择后的两个候选，不能据此推断普遍最优层。[逐层风险和选择](../results/lfm-transfer/selection.json) · [逐对统计与区间](../results/lfm-transfer/selection-pairs.csv) · [逐次重采样的胜者](../results/lfm-transfer/selection-bootstrap.csv)

| 512-token Vulkan 图的观测 | K=512 | K=8,192 | K=32,768 |
|---|---:|---:|---:|
| 4 个位置合计，每 120 对中实质反序数 | 2 | 1 | 0 |
| 4 个位置合计，重采样中缓存与真值得出不同胜者的次数 | 221 | 13 | 11 |
| 仅 512 末位，每 120 对中实质反序数 | 3 | 0 | 0 |
| 仅 512 末位，重采样中缓存与真值得出不同胜者的次数 | 424 | 27 | 16 |

K=512 将付出至少 0.0001 nat/词元选择后悔值的原预期未实现。默认 K=32,768 的选择后悔值低于该界。只取 512 末位是后续有效性检查，该面板的三个缓存也均选择第 1 层。独立二进制数据检查覆盖 3,456 行，完整 KL 的两种 binary64 计算最大差 1.07×10⁻¹⁴，三个上游 FP32 分数与逐词 binary64 重算的最大差均小于 2.63×10⁻⁶。[512 末位结果](../results/lfm-transfer/selection-endpoint-512.json) · [全部逐对结果](../results/lfm-transfer/selection-endpoint-512-pairs.csv) · [独立数值复核](../results/lfm-transfer/verification.json)

## 后端与前缀的有效性检查

最初的原生输出来自一次处理 512 个词元的 Vulkan 图。固定标题 SHA 最小的两篇文章，使用原分词器独立复核八个上下文和预测目标，再把完全相同的 F16 教师、Q4 基线、恢复第 1 层的模型交给 b13032 CPU 后端（Intel Core Ultra 9 185H、Alder Lake 内核、四线程）。CPU 与 Vulkan 的同模型差异远大于存储舍入，连教师的 argmax 也只在八个位置中的两个相同。两篇上的平均教师 KL 差（第 1 层减基线）为 CPU −0.172536、Vulkan −0.023613；对真实下一词元的 NLL 差为 CPU −0.257008、Vulkan +0.222343。[三模型的两后端比较](../results/lfm-transfer/cpu-vulkan.json) · [24 个位置/模型观测](../results/lfm-transfer/cpu-vulkan-rows.csv)

分别保留真实文章的前 128、256 或 384 个词元，把后缀替换成另一篇文章同位置的词元，固定输入总长。两个方向合计六次检验，在两个后端的教师向量均逐位相同。将同一前缀单独送入模型时，CPU 教师与 512 词元同批图的平均 KL 为 5.32×10⁻¹³，Vulkan 的相应数值为 0.383212。全新进程重复原图，两个后端各自都逐位复现自己的原始八行。这里观测到 Vulkan 对批次形状敏感；所检验的六次固定形状换后缀均没有改变输出。[CPU 逐前缀与后缀检查](../results/lfm-transfer/prefix-cpu.json) · [Vulkan 逐前缀与后缀检查](../results/lfm-transfer/prefix-vulkan.json)

用 LiquidAI 官方 safetensors 和 Transformers 4.56.2 的 Lfm2ForCausalLM 重新执行八个单前缀。原始 BF16 参数提升到 FP32，在 PyTorch 2.14.0+cu126 上使用 eager attention，关闭 TF32 和 KV 缓存。官方分词器给出相同的八套上下文和目标，其共享读出权重转成 F16 后，与 GGUF 的该张量有相同 SHA。以下 KL 均以这份独立执行的输出为教师，单位为 nat/词元。[官方固定权重](https://huggingface.co/LiquidAI/LFM2-350M/tree/f37d3f5c8c5484bc01dad379a595cf4c68c4e70e) · [逐行比较](../results/lfm-transfer/reference-hf-rows.csv) · [软件和权重收据](../results/lfm-transfer/reference-hf.json)

| 八个位置的对照执行 | 平均 KL | 最大 logit 绝对差 | argmax 一致 |
|---|---:|---:|---:|
| llama.cpp CPU，512 词元同批 | 0.0000080323 | 0.018345 | 8/8 |
| llama.cpp Vulkan，512 词元同批 | 0.806171 | 8.419867 | 2/8 |
| Transformers，512 词元同批 | 2.79×10⁻¹¹ | 0.0000434 | 8/8 |

八行对照支持把 CPU 运行作为更接近独立教师的参考。Vulkan 的两个选择结果只描述已归档的该设备、驱动和批图。以上对照及 [CPU 全面板补充协议](LFM_BACKEND_REPLICATION.md) 均在原 Vulkan 结果揭晓后提出，分别保存。

在同一张 RTX 4060 Laptop GPU 上，单独将 llama.cpp 的 Flash Attention 从自动改为禁用后，固定 512 词元图的 HF→Vulkan KL 从 0.806171 降至 0.001009，argmax 从 2/8 增至 8/8。独立运行官方发布的 `llama-server.exe` 分别处理八个真实前缀，将 `-fa auto` 改为 `-fa off` 后，argmax 与 HF 一致的位置从 3/8 增至 8/8；在各自返回的前 128 个词元上，与 HF 的最大对数概率差从 6.96424 降至 0.19561。服务器为生成一个词元保留上下文空间，使用其内置调度。两种调用路径都观察到开关影响，具体算子与驱动原因尚未分离。[仅依赖 Python 标准库的独立复现](../repro/lfm2-vulkan/README.md) · [原生库开关对照](../results/lfm-transfer/prefix-vulkan-no-flash.json) · [服务器开关对照](../results/lfm-transfer/vulkan-server-no-flash.json)

```powershell
python experiments/lfm_transfer_cpu.py
python experiments/lfm_transfer_prefix.py
python experiments/lfm_transfer_prefix.py --cpu
python experiments/lfm_transfer_hf.py fetch
python experiments/lfm_transfer_hf.py texts
# In the separate CUDA PyTorch + Transformers environment, after the CPU teacher has been collected:
python experiments/lfm_transfer_hf.py compare
python experiments/lfm_transfer_server.py
python experiments/lfm_transfer_prefix.py --no-flash
python experiments/lfm_transfer_server.py --no-flash
```
