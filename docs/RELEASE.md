# Offline review and source integrity

The [review packet](../review-package.zip) is the complete Git archive of [the scientific results commit](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/tree/55805aaf7218e050f80d9d75f1f90f7370587be1). The distribution commit adds this receipt and the ZIP. All 109 research files in the ZIP match their canonical Git blobs, including the papers, numeric forecasts, code, primary results, counterexamples and review notes.

| File | SHA-256 |
|---|---|
| `review-package.zip` | `8983e77bb1e4f7493336167f560de62dbc6b15b75cc1bba5787f7eaf9f0b77e8` |
| `paper/main.pdf` | `b4a0e135018722ef0092adc62f942952c020d816964c5d751d1e38ecdd4f7892` |
| `paper/decision-zh.pdf` | `5af1a0d1df9e06ed66527d9bcd8d5c463a01ac2225ef22a6f6fe96e03679ff45` |
| `figures/main.png` | `97fcdcceb281c2e643240af3220bc93ec2c2076a6cc6331a44b3e6652a12abee` |
| `figures/main-data.csv` | `5a806cd3f0a5a308b3dd1b35e09d0f7a02014ba8c4e0581712700592c1d8cb1b` |
| `paper/numbers.tex` | `3177155eba60d5d90984105c6280c804468ad85f7727c372410dbe66b7857710` |

In a fresh extraction, `python reproduce.py` regenerated the numerical inputs for all three tables, the numerical figure data and the figure. On the release environment, all three regenerated figure/data/TeX files matched the hashes above byte for byte. Fonts and plotting library versions may affect image bytes elsewhere. The standalone Transformer verifier reconstructed 27,216 document-by-checkpoint records across 42 runs and the primary summaries to a maximum absolute difference of $5.77\times10^{-15}$. Five structural tests also passed. For exact commands and source versions see [Data and computation](DATA.md).
