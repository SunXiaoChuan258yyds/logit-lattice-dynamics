# 2026-12-06 缓存论文交付收据

便携包由源提交 `8624c94bda863645e1a7d7a69547d6d528331eee` 导出，发行提交在同一源树上再保存 ZIP 和本收据。归档注释与源码提交相符，已核对全部 443 个文件的 Git blob。该归档的根可以直接运行 `python reproduce.py`。完整包另附 Git 历史、大型缓存及可分发研究输入。

| 文件 | SHA-256 | 已核对的内容 |
|---|---|---|
| review-package.zip | 6ef838f245671b40144b532285396055b5503ea2a820f3b3356b314bc3db9014 | 58,011,251 字节；443 个项目文件。 |
| paper/main.pdf | 031344a4453c219226d902736543fc56709069f175394bdafc00a69e286b6cd2 | 44 页，包含 0.01 nat 真实对照、同权限非自适应及两种简化选点结果、证明与历史实验。 |
| paper/decision-zh.pdf | 34cd087f6f2f80c9e38162c87ab995cca910dbf47f25b1f85a34280f08e2c4cb | 一页，新参考索引面板和独立审稿等级。 |

~~~sh
git archive --format=zip --output=review-copy.zip 8624c94bda863645e1a7d7a69547d6d528331eee -- . ':(exclude)review-package.zip'
~~~

完整包根目录有绑定发行提交的 `RELEASE.json`、整表校验、15 个大型数值缓存和资料许可。审阅者独立复算的快照与最终发行的差别见 [当前研究结论](CACHE_RESULTS.md) 和 [独立审稿](FINAL_CACHE_REVIEW.md)。英文版定稿补列同权限比较，评审绑定的 SHA 见其报告首页。
