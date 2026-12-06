# Release receipt

The [review archive](../review-package.zip) contains 267 files from [source commit 878c324f1f92b44be56b5962011af67979d5250e](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/tree/878c324f1f92b44be56b5962011af67979d5250e). Every member was checked against the corresponding Git blob. The distribution commit adds this receipt and updates the ZIP. All other paths are identical to the source commit.

The English manuscript is 26 pages. Its discussion ends on page six, before the impact and AI statements. The Chinese brief is one page. Both PDFs include the revised theoretical and empirical conclusions. The local reviewer recommends a Theory submission. [Full review](SECOND_REFEREE.md) · [Research results](CONFERENCE_RESULTS.md) · [Input and license guide](HANDOFF.md)

From an extracted copy with Python, NumPy and Matplotlib, run `python reproduce.py`. A clean extraction reconstructed the core JSON, the three figures and their underlying CSVs, numerical LaTeX cells and the checkpoint trajectory. It independently rescored the OPT-125m and Pythia-1B forecasts from paired held-out records. The proof checks include exact enumeration of small cases and a sharpness test. This run uses archived observations. The full package includes saved clean logits and the resources for model-based reruns.

~~~sh
git archive --format=zip --output=review-copy.zip 878c324f1f92b44be56b5962011af67979d5250e -- . ':(exclude)review-package.zip' ':(exclude)docs/RELEASE.md'
~~~

The hashes below apply to the canonical files inside the ZIP and to the ZIP itself. The larger handoff also carries repository history, input files, numerical caches, and licensed research papers. Each attachment has its own integrity record.

| Artifact | SHA-256 |
|---|---|
| `review-package.zip` | `5ff5900b5abd7ff777d8194d15b726ed6613e1884d9cb8a717927ea65a512089` |
| `paper/main.pdf` | `9a9abd71260dc040a7c6420930cb01848ae92efe01962523d22c1438faba2eb8` |
| `paper/decision-zh.pdf` | `49c7c8a1675bdf6762fffdf853510a33b1f6e32feac0952f382ed314f5a648a9` |
| `tables/revision.json` | `f055b55c50d733b48c3e51c730b238f9b0f5c3433d07475d4fa7a6bcbd8831f7` |
| `figures/decision.png` | `744911d53eedfb12377901851d7754f7da0f113264fb5d2e9e090ccf8bbfc7b7` |
| `figures/decision-data.csv` | `175813dfaee7ca5f4e4e6905db010a1a26bc0a4170bf8f1c3c49ac450fa2077d` |
| `figures/conference.png` | `c630bb1249f8e4c6f201e979ee7f0fb10755ce45258343024f9b79e182cd60b4` |
| `figures/conference-data.csv` | `a6e0b796d34706785113c607e6a6ba45a17bcac10838bdd5f77688d25ff7bc1e` |
| `figures/main.png` | `97fcdcceb281c2e643240af3220bc93ec2c2076a6cc6331a44b3e6652a12abee` |
| `figures/main-data.csv` | `5a806cd3f0a5a308b3dd1b35e09d0f7a02014ba8c4e0581712700592c1d8cb1b` |
| `paper/numbers.tex` | `3177155eba60d5d90984105c6280c804468ad85f7727c372410dbe66b7857710` |
| `paper/trajectory-results.tex` | `eb275609ada8b138c0266372f67838aba683b63aec036eb0ad8cf0e3e9fbe85c` |
| `results/trajectory/summary.json` | `80946ec61581fd57ed3c527b1332f91c9f66a2678047fb5a3a4bb70937f7ad2b` |
