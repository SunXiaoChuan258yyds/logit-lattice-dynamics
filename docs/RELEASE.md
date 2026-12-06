# 2026-12-07 论文与复现材料

当前主文讨论压缩教师能否保持量化候选排序。主文、附册、读者摘要和程序均以实际分支提交为准。此前各版及当时的评审保留在历史提交中。[研究结论](TRANSFER_RESULTS.md) · [主文](../paper/main.pdf) · [历史研究附册](../paper/companion.pdf) · [独立审稿](FINAL_TRANSFER_REVIEW.md)

|复现层次|材料|
|---|---|
|从逐位置分数生成论文核心表|`python reproduce.py --transfer-only --output reproduced`，可离线运行。源代码审阅 ZIP 包含这些数据，公开分支和个人全集还保留物理数值包。|
|从归档数值输出重新评分|个人研究 ZIP 包含 LFM 两种后端共 36 份全词表输出、两个 Qwen 样本共 300 段原始字节、独立 PyTorch 参考和原始许可证。解压后可运行 `python tools/restore_transfer_inputs.py` 还原运行路径。|
|从权重重新执行|LFM2 原始权重、F16/Q4 GGUF、量化清单及原生工具均在个人研究 ZIP。16 个升级文件可逐个生成并核对 SHA。历史 SmolLM2 原生输入在内嵌的旧完整发行中。|
|复核整个 Qwen 基准|全部 20,480 个比较位置、30 个原文件的核验信息、带位置清单和下载程序均保留。重新检查每个原始 logit 需要从指定仓库读取 62,119,731,200 字节。个人 ZIP 仅保存两个抽样面板的原始区段。原发布者的推理没有在本机重跑。|
|核对预注册、失败结果和先行工作|两次主要协议、CPU 复验、全预算与两项留出协议，各自保留 commit。论文引用的原文、版本和开放许可的附带 PDF 见 [references](../references/README.md)。|

个人全集还包含从同一提交导出的论文源码、完整 Git 历史 bundle、当前全部跟踪文件，以及前几轮项目输入与离线安装包。GitHub 上的 review-package.zip 是可携带的审查子集。个人数据、机器相关依赖和上游权重遵循各自的许可。此项目保留作者侧评审与人工投稿状态的区别，未向会议送审。

## 2026-12-06 版的发行记录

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
