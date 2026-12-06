# 新稿所用近邻文献与附件

核对日期为 2026-12-06。先按输出 logits 的量化、softmax 的 KL 目标和有限码本检索，再按平面凸多边形、子集和、共同阈值及固定边际耦合检索。下表给出最直接的数学或实践近邻。旧文献的版本和授权见[历史索引](参考文献索引.md)。

| 原文 | 已有结果和本稿的关系 |
|---|---|
| [Adler、Tang、Polyanskiy，ISIT 2021](https://web.mit.edu/jstang/www/papers/quantization_isit2021.pdf) | 定义 1、定理 1 对随机抽取的概率分布设计量化器，控制平均失真。这里给定一行 clean logits 和有限物理码本，求逐行最优编码与对已有包的最少读取。 |
| [Jordan 等，NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/37c5e5e5e44950fe20f9e6452d0373ec-Abstract-Conference.html) | 定理 4.2 给出二维 zonotope 的边界排序算法。按边斜率排序沿用已有几何；论证的增量是它在哪个方向给出离散 KL 精确解，以及其对编码和读回的不同后果。 |
| [Chee 等，COLT 2025](https://proceedings.mlr.press/v291/chee25a.html) | 固定网格后的权重舍入，在梯度具有低秩结构时给出泛化界。参数由样本和模型共同约束。这里直接优化各行的输出概率。 |
| [Anshumann 等，ACL 2025](https://aclanthology.org/2025.acl-long.885/) | 通过稀疏采样在期望下保留蒸馏梯度。其目标是学生训练。本文比较同字节的稠密与稀疏编码，只验证已存教师行的 forward KL。实际稀疏教师缓存另见 [DistillKit](https://github.com/arcee-ai/DistillKit) 与 [mlx-kld](https://github.com/asher/mlx-kld)。正文测量的是配有统一尾部的公开规格实现。 |
| [Bobkov、Houdré、Tetali，2006](https://doi.org/10.1007/BF02773835) | 命题 3.1 已含共同半径的子集质量表示。新稿另给固定半径阈值的高精度困难性和误差方案，并核对已有最大方差困难性。[逐项核对](COMPLEXITY_PRIOR.md) |
| [Madow，1949](https://doi.org/10.1214/aoms/1177729988)，[Wang 与 Wang，2016](https://doi.org/10.1287/moor.2015.0755)，[Haus，2015](https://arxiv.org/abs/1407.6475) | 系统抽样、完全混合与依赖边界为附录提供先行理论；已知边际下的期望风险与一份具体码包的预算判定属于不同观测问题。 |
| [Goibert 与 Dohmatob，2019](https://arxiv.org/abs/1906.11567v2) | 对抗标签平滑将质量移到不利类别。本文附录将目标替代与输出数值误差同时优化，两个误差共享同一个扰动。 |

本轮未找到直接陈述物理 64 码组在同一实际包上的相位读回分离的论文。这个判断限于已查到的来源。前缀扫描、排序、按判定段二分查找和子集和近似算法均有标准来源。文献文件由根目录六份 BibTeX 记录，论文给出实际使用的条目。

完整交付包另附两篇新收录的原版 PDF。两篇均保留原作者及文件内容，许可为 CC BY 4.0。其他论文保留出版社或作者链接。新附件的 SHA-256 如下。

| 附件 | SHA-256 | 版权与来源 |
|---|---|---|
| anshumann2025sparse.pdf | e922daa82e2df40512559d7dee649ed9e725eb75d8ada5fe2b49828da0b3735c | Anshumann、Zaidi、Kedia、Ahn、Kwon、K. Lee、H. Lee、J. Lee，ACL 2025，18085–18108 页。[原文](https://aclanthology.org/2025.acl-long.885/) · [ACL 许可](https://aclanthology.org/faq/copyright/) |
| chee2025discquant.pdf | 49a3f4625c2c2882e9f7fb490f4f32555de064e1359cfc3859f1a8c6d8c4df48 | J. Chee、A. Backurs、R. Heck、L. Zhang、J. Kulkarni、T. Rothvoss、S. Gopi，PMLR 291，924–951 页。[原文](https://proceedings.mlr.press/v291/chee25a.html) · [PMLR 许可](https://proceedings.mlr.press/pmlr-license-agreement.html) |
