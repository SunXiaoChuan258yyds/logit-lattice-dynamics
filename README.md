# 两两比较何时足以保证模型选择？

本仓库公开一篇关于模型选择审计的中英文论文、可复算的 Qwen 实例，以及支撑研究结论的源数据、历史实验和验证程序。

## 论文

- [英文论文（PDF）](paper/main.pdf) · [英文 LaTeX 源码](paper/main.tex)
- [中文全文（PDF）](paper/main-zh.pdf) · [中文 LaTeX 源码](paper/main-zh.tex)
- [中英文共用正文](paper/menu-audit.tex) · [证明与复算附录](paper/menu-proofs.tex)

论文研究这样的问题：如果每一对候选模型都能选出容差内的文件，能否据此保证更大的候选菜单也有合格选择？结果给出了确定性选择的有向环刻画、随机选择的有限菜单界、一个可复算的实测反例，以及一个对所有子菜单成立的充分性证书。

## 主要结果

- 对固定一个文件的确定性规则，损失表中的菜单失败可由一组有向否决环见证。一个共享二维 softmax 输出头可产生任意至少为三的奇数规模的最小失败菜单。
- 对收到菜单后才随机选文件的规则，若损失比较的有效仿射维数为 \(d\)，每个失败都有至多 \(d+1\) 个候选的见证。该上界可达。
- 在一段 GUM 演说和六份公开 Qwen3.5-0.8B 文件上，全部十五对均通过 0.0114 nat 容差，但指定三元组的最佳确定性超额为 0.01275886 nat。对该三元组随机抽样的最坏期望超额为 0.00685434 nat。示例可从原始评分回执逐项复算。
- 在 FastLocalExperts 的已公布三语料表上，我们验证了全部 65,535 个非空子菜单。对任意非负容差和与打印精度相容的分值，两两通过都推出全菜单通过。

[论文的局限性及对应文件](paper/limitations.tex)集中说明预注册容差、留出语料、聚合单位、参考身份、部署成本，以及历史研究中的失败预测与计时结果。每一项都链接到冻结版本中的原始记录。[49 张核心表](CORE-TABLES.md) · [历次研究与实验](RESEARCH_HISTORY.md) · [此前的 41 页完整英文稿](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/blob/bab8f39d3d77dae82adafd4dbf7ee5776242017d/paper/main.pdf)

## 复算

使用 Python 3.11 或更新版本，无需安装第三方依赖即可复算论文开篇使用的 Qwen 实例。

~~~sh
python examples/qwen_menu.py
~~~

运行后会逐对输出最佳选择，计算完整三元菜单、检验随机策略的原始与对偶证书，并输出舍入扰动界。若需逐字复现全部历史表格，请使用 CPython 3.11（本版核验环境为 3.11.14）。

~~~sh
python -I -S -B -X utf8 verify_core_tables.py --tables
~~~

输出为 49 张表，UTF-8/LF 内容的 SHA-256 为 `804f9a1afe6335954518de761a7c6dd357e6eceed44b20271c124e652f1d23f0`。首次使用前，可运行 `python -m unittest discover -s tests` 进行轻量核验。公开原始输入、许可、数据口径与逐项实验入口见 [外部来源和复算索引](research/prospective-audit/selfrun-common-input/external-demand/README.md)。

## 编译

需要 LaTeX、ICML 2027 官方样式和 BibTeX。进入 `paper/` 后，可用以下命令编译英文和中文版本。

~~~sh
latexmk -pdf -halt-on-error main.tex
latexmk -xelatex -halt-on-error main-zh.tex
~~~

中文版本需要 XeLaTeX、ctex 与 Fandol 中文字体。会议样式文件保存在 `paper/venue/`。

根目录及研究目录中的 `review-package.zip` 是历史冻结材料。当前版本的完整内容以本分支文件和上方两份 PDF 为准。

## 许可

仓库代码采用 MIT License。原始数据、第三方样式与模型文件受各自来源方的许可约束。请在使用完整归档前查看对应来源说明和哈希记录。
