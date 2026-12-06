# 当前研究版本与移交

本轮研究比较稀疏教师缓存与完整教师分布对真实量化候选的排序。在 59 篇 WikiText 文章的等字节选层试验中，默认 K=32,768 选对了层。K=512 选错了层，实际损失超过预注册界限。另一项 EWT 整网量化试验的两项主预测均未达到。[中文证据导航与完整复算命令](RANKING_RESULTS.md) · [英文论文](../paper/main.pdf) · [中文摘要](../paper/decision-zh.pdf)

| 用途 | 本轮资料 |
|---|---|
| 核对预测与失败条件 | [EWT 整网候选](RANKING_PROTOCOL.md) · [WikiText 等字节选层](LAYER_SELECTION_PROTOCOL.md) |
| 复算统计与核验原始输出 | [EWT 候选逐行得分](../results/candidate-ranking/measurements.csv) · [WikiText 逐层得分](../results/layer-selection/measurements.csv) · [31 个完整输出流的复核](../results/layer-selection/replay-verification.json) |
| 区分可访问信息与数值机制 | [稀疏评分源码](RANK_CONSUMER.md) · [自评分证书](RANK_FLOOR_AUDIT.md) · [隐状态重放](RANK_HIDDEN_CONTROL.md) · [头部和尾部的对照](../results/layer-selection/ablation-summary.json) |
| 查阅审阅材料 | 本轮作者侧独立评审为 4/6（弱接收），可信度 4/5，尚无强接收依据。[完整评审](RANKING_REFEREE.md) · [审阅问题与处理](../REVIEW_ISSUES.md) · [数学审校](RANK_MATH_REVIEW.md) |

## 此前版本的论文、评分与移交

以下页数及评分对应此前的缓存编码稿。其当时交付的论文和压缩包可由固定提交取回。[上一轮正式快照](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/tree/05f3b7dcaf3cb1625ee1122ded24ff5800df4055)

英文论文为 **Optimal Encoding and Partial Readback of Logit Caches**。阅读入口为 45 页[英文论文](../paper/main.pdf)和一页[中文摘要](../paper/decision-zh.pdf)。[研究结果](CACHE_RESULTS.md)列出理论、原始数据和失败预测。 [最终作者侧独立评审](FINAL_CACHE_REVIEW.md)给出 4/6，可信度 4/5；审阅后在论文中加入了同索引非自适应读取与两种同预算选点基线的比较。独立审稿不是正式会议录用，本文尚无会议决定。

| 用途 | 入口 |
|---|---|
| 查看数学证明 | `paper/main.tex` 引用的 `cell-proof.tex`、`block-support.tex`、`read-separation.tex`、`reference-index.tex`、`midpoint.tex` 等 |
| 复算主结果 | 项目根目录运行 `python reproduce.py`。环境为 Python 3.10 或更高版本、NumPy 和 Matplotlib；本文验收使用 Python 3.12。小实例 LP 附加测试使用 SciPy。 |
| 运行单包读取器 | `experiments/advice_reader.py` 只依赖标准库。预注册实验用独立 Python 进程、物理块文件和已经编译的参考索引。[接口与操作](../results/advice/README.md) |
| 重演模型端推理 | 各实验 results 子目录 README、推理记录，及[数据与环境移交](HANDOFF.md)。Federalist 新抽取的 288 行与历史完整 768 行/模型的 SHA 逐一匹配。 |
| 对照文献许可、原文和版本 | [本轮核对](CACHE_REFERENCES.md) · [此前索引](参考文献索引.md) |
| 复用技能 | [ml-theory-paper](../skills/ml-theory-paper/SKILL.md)。可将整个技能目录复制到个人 Codex 技能目录。 |

## 最新补充

最新稿包括等总字节稀疏缓存的预注册失败结果、实际写入软件的代码位置、无共享阈值时的随机读取试验，以及重新评阅。根目录的轻量审阅 ZIP 可以在 CPU 上复算；个人完整交付在本机另有含大型模型、环境依赖和源数据的分卷 ZIP。[新增结果](../results/sparse-tail/README.md) · [修订评阅](DEPLOYMENT_EDITORIAL_REVIEW.md)

## 此前版本的交付结构

仓库根的 `review-package.zip` 是从源提交导出的便携项目快照。它提供论文、图表、协议、代码、逐行研究结果、评语及技能；为避免递归，快照不包含存放它本身的 ZIP，也不含随后生成的交付收据。本机的大型完整包另含同一项目最终发行提交的 Git 历史、检查点、研究输入、数值缓存、十五个新增物理/参考数据文件、论文附件、单项和整包校验信息。大包根目录的《先读我.md》列出所选取的目录和可以离线运行的完整性检查。

网络来源和文件哈希使第三方可以自行获取原件。AG News 新闻全文、OPT-125m 原始权重、CUDA wheel 及部分旧语料列作外部输入；没有它们也能从已发布逐行观测复算论文主结论。原论文附件由其各自许可支配。大型输入及带本地绝对路径的交付材料仅保存在本机。

## 论文版本

先前研究原文与完整实验记录保留在 Git 历史与附录里。先前的 `1d15877b7b1de412b18112d9a45e3d8e736ddff8` 交付包编号和文件哈希仅用于识别当时版本。本轮统计所用的六个预测锁、部署边界与原始证据由各协议和研究报告给出。
