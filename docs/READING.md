# 论文阅读位置

## 数值原点、极小极大界与真实矩阵乘

1. Salishev、Volkovich、Granichin，附录 S8 表 S7。Pythia-70m 从 4.550 升到 6.681，作者将约 1.7 nat 归因于输出投影。本文的原生终点是独立复现。[作者原文](https://arxiv.org/html/2610.28958v1)
2. Kadav 等，§4.1 式 (6)。前向 KL 的 Fisher 二阶展开及量化前选取公共偏移已有直接先例。本文在逐坐标相对误差盒上匹配上下界，并在留出数据上比较强标量、截距和学习平移。[作者原文](https://arxiv.org/html/2609.31291)
3. Blanchard、Higham、Higham 分析 log-sum-exp 与 softmax 的浮点稳定性。存储输出向量时的舍入与函数内部指数计算须分别定位。[定版](https://doi.org/10.1093/imanum/draa038)

## 原随机舍入与训练曲线

1. **Chen 等，The Role of Quantization in Loss Spikes**。先读 §3.4 图 6、附录 C.1 和 C.4 图 21–22。注意对照包括语言模型输出头的矩阵乘。它提供了真实训练中应该检查输出数值误差的理由。本文将最终 logits 的一次转换另行测量。[原文 v2](https://arxiv.org/html/2610.38277v2)
2. **Gu 等关于低精度置信度失准的研究**。先看正文图 1–2，再读附录 B 定理 B.7、推论 B.8 与定理 B.18。共同平移后类间间隔可消失，作为已知的前向现象，这是审核本文原创边界的起点。[定版与附录](https://proceedings.mlr.press/v306/gu26j.html)
3. **Chatelain 与 de Oliveira Castro，Stochastic Rounding in Low-Precision Transformer Inference**。读 §5.2–5.3 与图 7。二阶展开分离漂移、曲率与方差。可对照本文 Reuters 在粗网格上何时偏离二阶预测。[原文 v2](https://arxiv.org/abs/2610.01889v2)
4. **Li、Chen、Huang、Wang 与 Wu，Unveiling the Role of Learning Rate Schedules via Functional Scaling Laws**。读 §3–5 中内禀时间的构造和 §6.2 的语言模型检验。它说明为何要从理论推出能被完整曲线反驳的预测。这里的弛豫时间按类概率秩区分，干预的是输出网格宽度。[原文](https://arxiv.org/html/2509.19189v2)

更接近几何插值、概率计分、舍入耦合和直通估计的原文见 [PRIOR_ART.md](PRIOR_ART.md) 与 [BibTeX](../refs.bib)。原论文的著作权和分发权属于各自作者及出版方。
