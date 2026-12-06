# Auditing randomized four-bit rows

At the preregistered 0.01-nat budget, an auditor that knew the writer used a common uniform certified 381, 379 and 377 of 384 draws within two block reads. The 99% prediction held on DistilGPT2 and missed on OPT-125M and Pythia-1B. All 1,152 decisions were eventually certified, within the registered binary-search bound. The predicted advantage of at least 20 percentage points over the unrestricted endpoint auditor held on all three checkpoints. Both auditors saw identical packed draws of writer A. Writer B sampled the adjacent rounding codes independently. [Preregistered protocol](../../docs/PHASE_READ_PROTOCOL.md)

## Primary decisions

Each checkpoint used the same 48 WikiText articles, two positions per article, and four repetitions per writer and position. Percentages in brackets are pointwise 95% percentile intervals from 4,000 resamples of the 48 articles using seed 20261301. The same article indices were used for both writers, all methods and checkpoints. The sampling unit includes both positions and all four repetitions. The intervals describe article variation for these fixed checkpoints.

| Checkpoint | A, known phase within two | A, unrestricted within two | A, paired gain in pp | B, unrestricted within two |
|---|---:|---:|---:|---:|
| DistilGPT2 | 381/384 [98.18, 100.00]% | 240/384 [53.12, 71.61]% | 36.72 [27.86, 46.09] | 252/384 [56.51, 74.74]% |
| OPT-125M | 379/384 [97.14, 99.74]% | 189/384 [40.10, 58.07]% | 49.48 [40.36, 58.59] | 193/384 [41.15, 59.38]% |
| Pythia-1B | 377/384 [96.61, 99.48]% | 149/384 [29.68, 48.18]% | 59.38 [50.25, 68.75] | 148/384 [29.43, 47.92]% |

The unrestricted auditor stopped after at most 196 of 786 blocks. In checkpoint order it resolved 333, 316, 339 draws of A and 353, 344, 351 draws of B. Every remaining transcript at 0.01 had both an explicitly feasible acceptable completion and an explicitly feasible rejecting completion. The directed guard was $10^{-10}$ nats. All certificates agreed with the full read oracle.

The two-block result was exact for the registered mass-ordered blocks on this panel. Every unresolved two-block transcript had witnesses on both sides of its budget, across all three budgets, both writers and all checkpoints. At 0.01 the counts of such transcripts were 144, 195 and 235 for A and 132, 191 and 236 for B. The separate two-block witness experiment below considers other block choices.

The oracle accepted 130, 160, 214 draws of A and 108, 123, 184 of B per 384. The paired B-minus-A acceptance differences were −5.73 [−10.16, −1.56], −9.64 [−15.10, −4.43] and −7.81 [−11.46, −3.91] percentage points. Comparing the expected loss of A with the budget before reading its payload gave 52, 62 and 56 incorrect predictions. The error percentages were 13.54 [9.37, 17.97], 16.15 [11.46, 21.61] and 14.58 [10.16, 19.27]. False acceptances accounted for 7, 15 and 9 mistakes respectively.

## Read cost

| Checkpoint | Writer and auditor | Mean blocks [95% interval] | Mean packed bytes [95% interval] | Including mandatory metadata, % of full bytes |
|---|---|---:|---:|---:|
| DistilGPT2 | A, known phase | 0.487 [0.383, 0.591] | 15.58 [12.25, 18.92] | 20.06 |
| | A, unrestricted | 47.31 [35.26, 60.24] | 1511.96 [1126.75, 1925.09] | 24.83 |
| | B, unrestricted | 39.27 [26.34, 53.19] | 1255.17 [842.05, 1699.67] | 24.01 |
| OPT-125M | A, known phase | 0.716 [0.604, 0.826] | 22.92 [19.33, 26.42] | 20.08 |
| | A, unrestricted | 60.97 [46.60, 75.69] | 1951.08 [1491.21, 2422.08] | 26.22 |
| | B, unrestricted | 47.19 [33.60, 61.64] | 1510.00 [1075.15, 1972.50] | 24.81 |
| Pythia-1B | A, known phase | 0.784 [0.680, 0.885] | 25.08 [21.75, 28.33] | 20.08 |
| | A, unrestricted | 60.91 [47.73, 74.80] | 1949.25 [1527.24, 2393.67] | 26.20 |
| | B, unrestricted | 52.66 [37.90, 68.64] | 1685.25 [1212.88, 2196.62] | 25.36 |

All methods receive the clean logits and 6,288 bytes of U4 group metadata per row. The complete packed code payload occupies 25,129, 25,136 and 25,152 bytes respectively. The expectation-only predictor reads zero packed bytes. An oracle with a retained writer seed can reconstruct the row with zero code reads. The bandwidth column charges the 6,288 metadata bytes in both numerator and denominator. Clean-logit preparation and transport, filesystem read-ahead and page traffic fall outside this count. Archived CPU audit timings begin after the per-row preprocessing and stop after the verdict. The summary includes those timings alongside payload and block fractions.

## Sensitivity

Each entry is the number of decisions certified within two block reads per 384 draws. The last column gives the number of expectation-only errors.

| Budget | Checkpoint | A, known phase | A, unrestricted | B, unrestricted | A, mean errors |
|---:|---|---:|---:|---:|---:|
| 0.002 | DistilGPT2 | 384 | 361 | 361 | 2 |
| 0.002 | OPT-125M | 384 | 346 | 349 | 7 |
| 0.002 | Pythia-1B | 383 | 288 | 292 | 17 |
| 0.03 | DistilGPT2 | 380 | 55 | 66 | 63 |
| 0.03 | OPT-125M | 383 | 86 | 97 | 36 |
| 0.03 | Pythia-1B | 377 | 82 | 83 | 32 |

## Reproduction

Run `python experiments/phase_score.py` from the repository root. It reconstructs all estimates and paired intervals from the three public compressed primary tables and checks them against [summary.json](summary.json). The same file records the clean and packed cache hashes, the largest changes after numerical stabilization, and the decision counts. Each checkpoint has 3,456 primary records. The stable physical rerun matched the archived final verdict, two-block verdict, block count and payload bytes in all 10,368 records.

With the three original `joint-<model>.npz` clean arrays and `phase-<model>.bin` payloads in `build/strong-cache`, the following PowerShell commands generate the verification records and a separate local copy of the summary.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
foreach ($model in "distilgpt2", "opt-125m", "pythia-1b") {
    python experiments/phase_score.py --cache build/strong-cache --verify-model $model --output "build/phase-stable-$model.json"
}
python experiments/phase_score.py --verification-dir build --output build/phase-summary.json
```

The registered phase search chooses the median remaining phase breakpoint. The retrospective search over constant-verdict runs and the exhaustive scan of two-block counterexamples have separate outputs. [Decision-run comparison](decision-runs.json) · [Two-block witnesses](two-block.json)
