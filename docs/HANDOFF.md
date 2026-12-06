# 论文与复现实验移交指南

当前交付包在根目录直接提供 `project/`、`history.bundle`、模型权重与输入、新旧数值缓存、文献及《先读我.md》。完整包内分项校验见 `SHA256SUMS`；最新实验见 [CACHE_RESULTS.md](CACHE_RESULTS.md)，最新复算与分发说明见 [RELEASE.md](RELEASE.md)。下文同时保留上一次嵌套 ZIP 发行的使用说明。

打开 `paper/main.pdf` 阅读英文论文，`paper/decision-zh.pdf` 是中文摘要。英文与中文的编辑入口分别为 `paper/main.tex` 和 `paper/decision-zh.tex`。正文、证明、表格、插图、文献库、作者模板和原始数值均随主包提供。公共仓库首页列出主要发现与实验入口。

| 想查什么 | 从哪里开始 |
|---|---|
| 每项科学主张、成立条件和未通过的预测 | `docs/CONFERENCE_RESULTS.md`、`REVIEW_ISSUES.md`、各实验的 `*_PREREG.md` |
| 看预测、原始测量和模型历史 | `forecasts/`、`results/`、`tables/`；冻结预测的提交可在随包 Git 历史中按 SHA 查看 |
| 修改论文或查引文 | `paper/`、`figures/`、根目录的 `.bib` 文献库；`paper/venue/README.md` 记载模板来源与校验值 |
| 从已有数据重建论文数值和图 | 根目录 `reproduce.py`；使用空的输出目录。正常重建在 CPU 完成 |
| 从原文、模型权重重新训练或测量 | `docs/DATA.md`、`experiments/`、`results/{gemm,origin,trajectory,transfer,transfer-1b}/README.md`、`docs/{SHARED,NOISE}_RESULTS.md` |
| 复用研究工作流 | `skills/ml-theory-paper/` |

## 恢复项目与历史

主包中的 `project/` 可直接阅读。若需使用实验中的 Git 锁或修改后重新提交，在主包解压目录执行以下命令。Git 会恢复归档时的准确分支与提交。提交号、分支、标签及文件数见 `RELEASE.json`，每个 ZIP 成员的 SHA-256 见同层 `MANIFEST.sha256`。不需要访问 GitHub。

~~~sh
git clone history.bundle research
git -C research log --oneline --all
~~~

总包内有项目包、研究输入包和文献包三份 ZIP。先解开外层，再从项目包恢复 Git 项目，将研究输入包解压到与 `research/` 并列的 `inputs/`。文献包可独立解压阅读，内附可分发原文、署名、许可证和逐篇校验值。可从已恢复的项目用标准库和 Git 重新验收包。第二条还会核对外部输入的固定 SHA-256。

~~~sh
python research/tools/package_handoff.py verify PATH_TO_PROJECT_ZIP
python research/tools/research_inputs.py verify PATH_TO_INPUTS_ZIP
~~~

## 重建论文图表

已安装 Python 3.10 以上、NumPy 和 Matplotlib 时，在 `research/` 中执行 `python reproduce.py`。输出写入 `reproduced/`。若需重新排版，在 `paper/` 中执行 `latexmk -pdf main.tex` 和 `xelatex decision-zh.tex`，排版需要含相应字体与宏包的 TeX 环境。

Windows x64 的 CPython 3.12 可直接使用研究输入包中的 `wheels/`。其中保存 NumPy 2.5.3、Matplotlib 3.11.2 及其依赖的原版 wheel。以下是从 `research/` 建立新环境的 PowerShell 命令。请用能运行的 Python 3.12 解释器执行第一行。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install --no-index --find-links ..\inputs\wheels numpy==2.5.3 matplotlib==3.11.2
.\.venv\Scripts\python reproduce.py
~~~

## 第三方输入与使用条件

本地大包供非商业研究复现实验。各第三方文件保留各自许可。逐文件的来源地址、固定版本、SHA-256、大小和是否随包提供，均可在 [输入目录](RESEARCH_INPUTS.json) 中查到。目录名与原实验命令中的占位路径对应。

| 输入 | 位置与条款 |
|---|---|
| EleutherAI Pythia-14m、Pythia-70m、Pythia-1B、DistilBERT 团队的 DistilGPT2 | 原版权重、配置及 tokenizer 位于 `models/`。四个固定版本的模型卡和 Apache-2.0 全文在 `notices/`。Pythia-70m 模型卡把 154 个中间检查点列为同系列模型。DistilGPT2 源自 GPT-2，另附 OpenAI 原始许可 |
| Pythia-70m 八个历史步 | `trajectory/{0,512,4000,16000,32000,64000,96000,143000}/` 各含五个固定文件。每个文件均核对已冻结的官方 SHA-256。早期权重可按固定的历史提交重新获取。两个清单由 `results/trajectory/manifest.json` 的 `sources` 生成 |
| Brown、Reuters-21578、总统就职演说 | 存于 `corpora/`，保持上游档案字节与包内署名。Brown 的 README 明许再分发，NLTK 标明非商业使用。Reuters Ltd. 和 Carnegie Group, Inc. 只许可研究用途分发，使用时应注明 **Reuters-21578, Distribution 1.0** 与原始地址。就职演说的 NLTK 条目标明公有领域。相应 NLTK 说明见 `notices/`。[Reuters 原始项目](https://kdd.ics.uci.edu/databases/reuters21578/reuters21578.html) |
| Cornell 影评、20 Newsgroups、EWT 训练与测试文本 | 从原始站点取得。Cornell 数据集的 NLTK 元数据列出 CC BY 4.0，包内说明原始影评来自 IMDb 收录的第三方作者；20 Newsgroups 同样包含原作者帖子。EWT 的 CC BY-SA 4.0 明确适用于标注与数据库，原文可能另有权利人。[Cornell](https://www.cs.cornell.edu/people/pabo/movie-review-data/) · [20 Newsgroups](https://people.csail.mit.edu/jrennie/20Newsgroups/) · [EWT 权利说明](https://github.com/UniversalDependencies/UD_English-EWT/blob/4dc8e10cf32352e11ab2c46e024b19853b91546e/README.md#licensecopyright) |
| Meta OPT-125m | 从 `27dcfa74d334bc871f3234de431e71c6eeba5dd6` 获取模型、配置与 tokenizer，按 Meta 非商业研究许可使用。随包附其许可文本，文件对应 `models/opt-125m/`。[固定模型版本](https://huggingface.co/facebook/opt-125m/tree/27dcfa74d334bc871f3234de431e71c6eeba5dd6) |
| 推理、CUDA 运行环境 | 索引列有此 Windows/Python 组合的一套 wheel 与哈希，含 PyTorch 2.14.0+cu126、Transformers 4.48.3、Tokenizers 0.21.4、Accelerate 1.6.0、SciPy 等。除 CUDA wheel 外，Python 推理依赖已原样附在输入包；其署名与许可保存在 wheel 内，Tokenizers 另附上游许可证。CUDA wheel 内带多种 NVIDIA 二进制库，按原渠道获取。可按索引中的名称和版本到 PyPI 的相应发行页获取 wheel 随附软件的源代码。CUDA BF16 实验需配有支持该精度的 NVIDIA GPU 及驱动。数值重建无需这些包 |
| 参考文献与工具 | 全部条目及各版本的转载许可见 项目的 `docs/参考文献索引.md` 和总包内的文献 ZIP；根目录 `.bib` 提供完整可编辑的书目数据。个别论文原文的转载许可未逐篇取得，使用 DOI、arXiv 或出版社链接阅读。CPython、系统驱动和 TeX 发行版由接收方安装 |

## 从原文与权重重新测量

解开研究输入包后，从 `research/` 执行以下命令可按使用者自己取得的上游使用许可补齐其余文件。脚本按固定文件名重新读取，并逐字节核对哈希；已存在的文件通过检查即可复用。为一次准备可断网的机器，可在有网机器上先完成这一阶段。若使用本机旧实验已有副本，`--local-map` 接受路径映射 JSON，全程从本机读取。该私有映射只供本机使用，可包含个人路径。

~~~powershell
python tools/research_inputs.py restore --root ..\inputs --group external
.\.venv\Scripts\python -m pip install --no-index --find-links ..\inputs\wheels torch==2.14.0+cu126 transformers==4.48.3 accelerate==1.6.0 scipy threadpoolctl
.\.venv\Scripts\python -m pip check
~~~

模型路径参数指向 `inputs/models/` 下相应子目录。Brown、电影评论、Reuters 位于 `inputs/corpora/`，就职演说与 20 Newsgroups 使用实验程序要求的 SHA-256 作为缓存文件名；EWT 测试文件位于 `inputs/corpora/`，EWT 训练文件随历史步路径放在 `inputs/trajectory/`。请在单独的恢复副本中运行训练和预测，按各实验文档指定的协议与预测版本切换 Git 工作树，并保留已发布的数值原件。八步轨迹的 `--cache` 直接指向补齐后的 `inputs/trajectory/`。原论文测量的各软件版本见每项实验的 `manifest.json` 或 `provenance.json`；部分实验记录为 NumPy 2.5.5，随包 CPU 重建环境使用 2.5.3。

有限舍入区间实验复用 EWT 测试集上的 384 条完整词表行。在有对应模型和测试语料的副本内，分别对 14m 与 70m 执行 `python experiments/probe_rows.py 14m --model-dir ../inputs/models/pythia-14m --corpus ../inputs/corpora/en_ewt-ud-test.conllu --out ../rows/rows-14m.npz`（第二次把 14m 改为 70m）。`python experiments/finite_panel.py --help` 和 `python tests/finite_interval_panel.py --help` 给出重新计算并独立核验的参数。

从固定 Git 提交重新制作主包可运行 `python tools/package_handoff.py build --rev COMMIT --out PROJECT.zip`；从完整输入目录重建可分发部分可运行 `python tools/research_inputs.py pack --root INPUTS --out RESEARCH-INPUTS.zip`。这两个命令都在写出后实际校验包。
