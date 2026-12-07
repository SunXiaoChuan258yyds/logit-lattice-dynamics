# A pilot-based interval for certificate cost

[The manuscript fragment](pilot.tex) gives the finite-population bound, its proof, a matching information limitation for missed exceptional articles, and the historical results. Its target is the first *deterministic* cache certificate for the initial packet winner under a specified case order. The statistical interval concerns the acquisition budget to reach that certificate. It cannot authorize a certificate for an unopened completion.

## Historical experiments

The two panels and their published dense counts were known before this study. The physical run drew one uniform subset without replacement for each panel using an OS-generated rank, stored that rank and the visible inputs, reopened the selected articles, sealed the cost forecasts, and then compared the replies and outcomes against the complete historical archive. The rank generator refuses to overwrite or replace the recorded draw. The same numerical files support later deterministic reproduction.

| Panel | Uniform paid pilot | Distinct FP32 rows read | Paid teacher payload | Zero-read midpoint / true static | After-pilot midpoint / actual paid schedule | Logical / 90% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen | 3 of 21 | 24 | 23,838,720 B | 9 / 8 | 10 / 9 | [6,22] / [6,22] |
| LFM2 | 6 of 48 | 24 | 6,291,456 B | 36 / 35 | 37 / 36 | [18,49] / [18,49] |

The Qwen NPY headers contributed a further 3,072 B on the selected reads. The upstream format has 248,320 padded FP32 values per row, of which 248,070 are scored. LFM2 needed an additional 50,331,776 B of one-off teacher-NPY archive extraction, plus candidate arrays required by every reader. The case-level LFM2 bytes are the seekable teacher replies after staging. We did not pay for an external service. One exact replay opened the records on disk, and 192 computer-simulated pilot redraws subsequently account for the corresponding distinct case costs. A changed cap is recorded as a true change to the schedule when a random pilot would fetch cases outside the winning static prefix.

| Conditional on a uniform paid pilot | Qwen, 3 | Qwen, 6 | LFM2, 6 | LFM2, 12 |
| --- | ---: | ---: | ---: | ---: |
| Median actual pilot-first stopping cost | 9 | 10 | 36 | 36 |
| Median lower / upper endpoint | 6 / 22 | 8 / 22 | 18 / 49 | 23 / 49 |
| Mean width under the logical interval | 16.05 | 13.94 | 31.33 | 27.27 |
| Mean width under the 90% random-pilot interval | 16.05 | 13.94 | 31.33 | 25.52 |
| Observed coverage across 192 redraws | 192/192 | 192/192 | 192/192 | 192/192 |

The upper endpoint $N+1$ means the initial candidate may fail to certify, even after the full census. Width is measured in these coded outcomes. Before considering the outcome of any new panel, retain the zero-read midpoint and packet score as baselines. Across the published 1,000 random orders the true 2.5/50/97.5 percentiles are 11/14/16 and 40/43/45, compared with the midpoint's 11/14/17 and 41/44/45. The random order distribution is a diagnostic on fixed data.

Giving each point estimator the same pilot, a control-variate regression using the average signed residual divided by case width improved the Qwen fixed-order forecast and worsened the LFM2 forecast. For 3 and 6 uniform pilot cases respectively, the average absolute static-cost errors were 0.990/0.661 for direct point imputation, 0.438/0.854 for full calibration, and 0.896/0.969 for the standard Horvitz–Thompson correction. A half-sized correction gave 0.719/0.432. These are empirical estimates over the same datasets, with no guarantee that first-crossing bias or point error will decrease. Unbiasedness applies only to each fixed prefix total from the survey difference estimator. Deterministic-width prefixes have zero inclusion probability outside the prefix. They do not justify that design inference.

## Interpretation and decision

The tolerance proof treats each fixed panel as a finite population, allows arbitrary heterogeneous article effects, and permits residuals to correlate across rivals and with article priority. The known frame, truly uniform pilot, stable article replies and faithful additive bounds are required. A small pilot can give a narrow interval when its residuals are small and the remaining exceptions cannot dominate a crossing. Here the two physical-pilot intervals were correct but too wide to rule out noncertification. A reader paying for a pilot should freeze an operational budget boundary and test whether the interval settles it, report width and paid reads against the direct static order, and show the zero-read midpoint's absolute error. The results do not support routine paid calibration on these two old libraries.

A second local mathematical collaborator independently checked the rank argument, strict ties, endpoint convention, joint rival and prefix coverage, and the census and zero-width cases. Selecting the pilot size from observed outcomes would require a separate sequential calibration. The independent check addressed the theorem, without access to any prospective results.

The order-statistic confidence calculation and design-based weighting are classical. The cost-specific part propagates one casewise tolerance event through the packet's competing interval sums, including the change of acquisition schedule. [Finite-population order-statistic confidence limits](https://www.tandfonline.com/doi/abs/10.1080/01621459.1987.10478420), [active testing](https://proceedings.mlr.press/v139/kossen21a.html), [confidence sequences for sampling without replacement](https://proceedings.neurips.cc/paper/2020/hash/e96c7de8f6390b1e6c71556e4e0a4959-Abstract.html).

## Reproduce

Set `OLD_MARKET_RESULTS` to the historical repository's `results` folder containing `market`, `market_cross_family`, and `lfm-transfer-cpu`. In a full checkout containing those original entries the environment variable may be omitted. The scripts do not take a prospective family or a new corpus.

1. `python -B check.py` enumerates 1,009 rank subsets, tests 420 multi-rival schedules on synthetic data, and regenerates the original random-order and midpoint sensitivity diagnostics in `checks.json`.
2. `python -B study.py --draws 192` recomputes `old-panels.json`. It also retains the less successful localized and deterministic-head-plus-random designs. Monte Carlo percentiles are over draws within a panel.
3. The original random choices and their ranks are in `physical-draw/draw.json`. To reconstruct the same paid forecasts, use the existing draw and run `python -B physical.py read --old-qwen PATH_TO_Q35_MARKET --old-lfm-zip PATH_TO_TRANSFER_RESEARCH_ZIP`, then `python -B physical.py score`. Actual input identities, read bytes, individual replies, and the SHA-256 of each forecast appear in the JSON files. To conduct a different historical experiment, specify a fresh `--folder` for all three commands and call `draw` there first.
