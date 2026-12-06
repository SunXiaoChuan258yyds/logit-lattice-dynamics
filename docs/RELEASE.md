# Conference research release

The [offline review archive](../review-package.zip) contains 219 research files from [source commit a408140874fa810c1e77312ecef8e8a101e82ba8](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/tree/a408140874fa810c1e77312ecef8e8a101e82ba8). Each member was checked against its Git blob. The archive excludes the archive itself and this distribution receipt, so these are the only two paths in the release commit after the source snapshot.

~~~sh
git archive --format=zip --output=review-copy.zip a408140874fa810c1e77312ecef8e8a101e82ba8 -- . ':(exclude)review-package.zip' ':(exclude)docs/RELEASE.md'
~~~

From an extracted copy with NumPy and Matplotlib installed, run `python reproduce.py`. It reads archived measurements and writes newly computed outputs under `reproduced/`. A release-environment run in a fresh extraction reproduced both figures, their CSV data, and the earlier numerical LaTeX cells byte for byte. The native longitudinal table and JSON were verified separately from 24,576 row/center observations. Actual model inference and CUDA reruns require the model/corpus dependencies and hardware described in the experiment folders. [Data and commands](DATA.md) · [Held-out findings](CONFERENCE_RESULTS.md)

The published English PDF uses the ICML anonymous research format and includes the proofs, impact statement, AI disclosure, references and supplementary results. The Chinese brief is one page. The separately installable research workflow is at [skills/ml-theory-paper](../skills/ml-theory-paper/SKILL.md).

| File | SHA-256 |
|---|---|
| `review-package.zip` | `b5ed7fef21f2d6ca6d96228c0692c330bd23630485ce1214a1dd97275985149c` |
| `paper/main.pdf` | `a14a56fed61e92a02e06bcc1a0d94c0dac35554049ff96e0b156a8e9594e3889` |
| `paper/decision-zh.pdf` | `ff00b4f4c3762dc4955d73f04c36c757dd908687bf8532014ec6fdbf2301acce` |
| `figures/conference.png` | `c630bb1249f8e4c6f201e979ee7f0fb10755ce45258343024f9b79e182cd60b4` |
| `figures/conference-data.csv` | `a6e0b796d34706785113c607e6a6ba45a17bcac10838bdd5f77688d25ff7bc1e` |
| `paper/trajectory-results.tex` | `95342db06c7d6d84c48b2dc49a9ae94d405338502536188d3debf330035c98e3` |
| `results/trajectory/summary.json` | `cf7dee7837707cfc59131528dd8751653e639d43047d6f1be72be2094c05fb96` |
| `figures/main.png` | `97fcdcceb281c2e643240af3220bc93ec2c2076a6cc6331a44b3e6652a12abee` |
| `figures/main-data.csv` | `5a806cd3f0a5a308b3dd1b35e09d0f7a02014ba8c4e0581712700592c1d8cb1b` |
| `paper/numbers.tex` | `3177155eba60d5d90984105c6280c804468ad85f7727c372410dbe66b7857710` |
