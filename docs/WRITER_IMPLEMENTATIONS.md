# 随机舍入与稀疏教师缓存的公开实现

核对日期为 2026-12-06。行共享随机阈值有公开的量化训练实例，均匀回填遗漏词元也有实际使用的教师评分缓存。两项证据对应不同系统。本次核到的外部实现中，没有一个同时实现本文的行共享 U4 教师缓存、64 码物理块及部分读取判定。

## 随机数在哪些坐标间共享

| 来源 | 代码或实验实际执行的操作 | 对本文的适用范围 |
| --- | --- | --- |
| Google AQT，`cdf2d0b3` | 整数量化的随机舍入配置允许指定共享轴。开启随机舍入而沿用空轴列表时，JAX 按完整张量形状产生伪随机数。选择共享轴后，生成器将这些轴的长度置为 1，整数内核把噪声广播加到输入后再裁剪、取整。 | 对形状为“词元、块、块内坐标”的张量，共享后两轴给每行一个噪声值，只共享末轴给每块一个值。这是源码支持的配置含义。相同 PRNG 种子本身不能推出阈值在行内相同。[配置](https://github.com/google/aqt/blob/cdf2d0b3301115cce32aed88025b4bf82bcd3e23/aqt/jax/v2/config.py#L174-L195) · [噪声形状和生成器](https://github.com/google/aqt/blob/cdf2d0b3301115cce32aed88025b4bf82bcd3e23/aqt/jax/v2/stochastic_rounding.py#L25-L46) · [整数内核](https://github.com/google/aqt/blob/cdf2d0b3301115cce32aed88025b4bf82bcd3e23/aqt/jax/v2/numerics/int_numerics.py#L87-L106) |
| Wang 等，S3R，arXiv:2610.36587v1 | 作者在 JAX/TPU 上运行 INT8 反向传播，每个词元生成一个阈值，沿隐藏维广播，量化上游梯度。实现使用半格偏移的 7 位阈值。 | 逐行共享有实际使用场景。该实验测量训练质量和吞吐。把本文判定方法迁移到这一有限随机数网格时，须先按实际并列规则枚举可达包，再统计判定段。文章没有测试教师输出缓存。[原文 §III-B、图 1 和 §IV](https://arxiv.org/html/2610.36587v1) |
| llama.cpp，`918fe468` | `llama-perplexity` 可先保存参考模型的输出，之后按文件比较另一模型。写包函数把行下限截至距最大 logit 至多 16，保存行尺度和最小对数概率，向最近整数取整为 U16 码。 | 这是确实用于输出分布评估的稠密缓存。此写入路径是确定性的，本文共享随机写入的读块统计不能由该工具的使用直接推出。[命令与用途](https://github.com/ggml-org/llama.cpp/blob/918fe468dbaae80bcdaf975c1b368023f2578ead/tools/perplexity/README.md#L14-L23) · [写包循环](https://github.com/ggml-org/llama.cpp/blob/918fe468dbaae80bcdaf975c1b368023f2578ead/tools/perplexity/perplexity.cpp#L79-L105) |

本文在 WikiText 上对同一行比较一个随机数与逐坐标随机数，并另外考察每个物理块可单独选择阈值时的最坏情形。后者的下界依赖读者必须覆盖哪些合法补全。它不要求知道每种补全的发生概率。两块内判定的实测比例则依赖具体写入器、输入行和预算。[写包回放](../experiments/phase_read.py) · [物理块下界](../paper/read-separation.tex)

## 稀疏教师缓存如何处理遗漏词元

| 来源 | 从记录中恢复什么 | 评价的对象 |
| --- | --- | --- |
| mlx-kld，`320fd6e3` | 写入 int32 词元编号和 BF16 的 top-K 教师对数概率。读取时从已存 top-K 质量算出余量，除以遗漏类别数；实现对舍入后头部质量提供数值保护。 | 以均匀尾重建教师为第一参数、完整学生为第二参数计算 KL。写入时还给原教师本身评分，从而得到 KL(重建教师‖原教师)。本文的方向是 KL(原教师‖重建教师)。[写入及自评分](https://github.com/asher/mlx-kld/blob/320fd6e3c6cb6e5ec4218021a1a7124f68d9f9a2/src/mlx_kld/cache.py#L483-L506) · [残余质量与尾项](https://github.com/asher/mlx-kld/blob/320fd6e3c6cb6e5ec4218021a1a7124f68d9f9a2/src/mlx_kld/kld_math.py#L76-L107) |
| Arcee DistillKit，`59573b8b` | 稀疏 KL 提供 `SYMMETRIC_UNIFORM` 选项。给定教师与学生在保留类别之外的总质量 $a,b$，尾项按 $a\ln(a/b)$ 计算，相当于把尾部合并为一个类别。该函数的默认选项是 `ZERO`。 | 合并两侧的尾质量可用于稀疏蒸馏，但不会检出学生在遗漏词元之间重新分配质量。引用时应说明所用选项。[尾项实现](https://github.com/arcee-ai/DistillKit/blob/59573b8bfe3e3800bf7f92ae803fbf7971cd07ec/distillkit/lossfuncs/kl.py#L47-L73) · [函数默认值与接口](https://github.com/arcee-ai/DistillKit/blob/59573b8bfe3e3800bf7f92ae803fbf7971cd07ec/distillkit/lossfuncs/kl.py#L90-L116) |

本文等字节 FP16 对照从未量化教师求得遗漏类别的平均概率，把它的对数存入头部，并逐项写入 uint16 编号和 FP16 对数概率。mlx-kld 从已舍入的保留项还原余量，同样采用均匀尾原则，实际字节和数值误差可以不同。正文可据此说明补尾原则有公共实现，并把三模型的准确度排序限定到实测的封包和失真方向。[本项目等字节实现](../experiments/encoder_whole.py)
