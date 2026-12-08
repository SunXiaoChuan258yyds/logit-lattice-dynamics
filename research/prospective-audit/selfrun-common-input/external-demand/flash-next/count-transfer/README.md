# Count and categorical writers on Flash-Next

The paired native mean is **+0.009140285655 nat per position** (turboderp minus XeStrata) on the 40 registered Flash-Next positions. The first stochastic count archive uses 62,336 bytes versus 466,255 bytes for the earlier exact native record. Across 128 count-writer realizations, the pooled choice and all ten document choices agree with the source. The 18-bit categorical control gives the same pooled decision in all 128 realizations at either byte cap. On document 9 it selects the wrong file in 37/128 and 43/128 draws. [Preregistered transfer](PROTOCOL.md) · [Existing scoring study](../scorer-transfer/README.md).

## Physical messages and pooled accuracy

| Writer | Bytes | Samples per row | Unspent B | First estimate | Mean absolute error | Conditional SD | Expected excess upper |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stochastic counts | 62,336 | n/a | n/a | +0.009141158 | 4.42784e-06 | 5.12389e-06 | 2.87234e-09 |
| Nearest counts | 44,601 | n/a | n/a | +0.008862282 | 0.000278004 | 0 | 0 |
| Categorical, count cap | 62,248 | 680 | 88 | +0.010411684 | 0.000830965 | 0.00104579 | 0.000118107 |
| Categorical, nearest cap | 44,528 | 483 | 73 | +0.011032637 | 0.000979785 | 0.00124087 | 0.000165407 |

The randomized estimators have the same pooled expectation, +0.009140322194. Its difference from native is +3.654e-08 nat. The nearest record has one outcome. Its expected excess on a fixed pair is exactly its measured excess. All physical sizes include row identities, vocabulary, source identity, exact active masses and integrity checks. The categorical allocations charge the complete directory and every partial byte. The realized count budget can vary on other draws. [Message hashes](archives.json).

## Document-level conditional risk

Each of the ten rows uses four positions. The expectation column applies to the three randomized estimators. The nearest column gives its deterministic estimate. Each randomized cell shows conditional SD, the upper bound on expected excess in nats, and the count of strictly wrong draws out of 128. Every tied-draw count is zero.

| Document | True native G | Expected stochastic G | Nearest G | Count SD / upper / wrong | 680 IDs SD / upper / wrong | 483 IDs SD / upper / wrong |
|---|---:|---:|---:|---:|---:|---:|
| wiki2_r0 | +0.025795792 | +0.025795785 | +0.025786906 | 7e-06 / 1.9e-09 / 0 | 0.00184 / 0.000131 / 0 | 0.00219 / 0.000184 / 0 |
| wiki2_r1 | -0.011240045 | -0.011240042 | -0.011277129 | 5.05e-06 / 2.27e-09 / 0 | 0.00118 / 0.000123 / 0 | 0.0014 / 0.000172 / 0 |
| wiki2_r2 | +0.009834170 | +0.009834166 | +0.009741589 | 1.07e-05 / 1.16e-08 / 0 | 0.00233 / 0.000524 / 0 | 0.00277 / 0.000723 / 0 |
| wiki2_r3 | +0.052910150 | +0.052910313 | +0.050188299 | 4.59e-05 / 3.97e-08 / 0 | 0.00536 / 0.000538 / 0 | 0.00636 / 0.000754 / 0 |
| wiki2_r4 | -0.003344984 | -0.003344894 | -0.003287545 | 5.02e-06 / 7.52e-09 / 0 | 0.00137 / 0.00048 / 1 | 0.00162 / 0.000638 / 5 |
| wiki2_r5 | +0.087746939 | +0.087746986 | +0.087645252 | 7.5e-06 / 6.4e-10 / 0 | 0.00243 / 6.7e-05 / 0 | 0.00288 / 9.43e-05 / 0 |
| wiki2_r6 | +0.032092139 | +0.032092142 | +0.032098135 | 2.15e-06 / 1.44e-10 / 0 | 0.00333 / 0.000342 / 0 | 0.00395 / 0.000479 / 0 |
| wiki2_r7 | -0.078950517 | -0.078950474 | -0.078976205 | 9.28e-06 / 1.09e-09 / 0 | 0.00654 / 0.000539 / 0 | 0.00776 / 0.000756 / 0 |
| wiki2_r8 | -0.024597694 | -0.024597682 | -0.024477078 | 8.46e-06 / 2.91e-09 / 0 | 0.0018 / 0.00013 / 0 | 0.00213 / 0.000183 / 0 |
| wiki2_r9 | +0.001156908 | +0.001156922 | +0.001180594 | 9.47e-06 / 7.75e-08 / 0 | 0.00234 / 0.00093 / 37 | 0.00278 / 0.000986 / 43 |

The count-writer bound is below 0.0001 nat on all ten documents. Each categorical budget meets that bound on one document. The two categorical budgets give 38 and 48 document-level wrong decisions in total across the 128 common draws. Averaging the four-position decisions answers a different question from making one pooled choice. The documents and their pooled mean reuse the same bytes. [Per-scope exact means, variances and all draws](results.json).

## Existing Qwen3.5-4B comparison

| Fixed pair | Writer | Native G | Expected G | Conditional SD | Expected excess upper | Measured mean excess | Strict flips / draws |
|---|---|---:|---:|---:|---:|---:|---:|
| target/naive | Stochastic counts | +0.000292364 | +0.000292377 | 5.0652e-06 | 8.7722e-08 | 0 | 0/128 |
| target/naive | Nearest counts | +0.000292364 | +0.000246969 | 0 | 0 | 0 | 0/1 |
| target/naive | Categorical, count cap | +0.000292364 | +0.000292377 | 0.0007078 | 0.00024975 | 8.4512e-05 | 37/128 |
| target/naive | Categorical, nearest cap | +0.000292364 | +0.000292377 | 0.00079395 | 0.00025745 | 8.6796e-05 | 38/128 |
| target-B/bartowski | Stochastic counts | -0.003428745 | -0.003428737 | 4.7886e-06 | 6.6879e-09 | 0 | 0/128 |
| target-B/bartowski | Nearest counts | -0.003428745 | -0.003460395 | 0 | 0 | 0 | 0/1 |
| target-B/bartowski | Categorical, count cap | -0.003428745 | -0.003428737 | 0.00064196 | 0.00011612 | 0 | 0/128 |
| target-B/bartowski | Categorical, nearest cap | -0.003428745 | -0.003428737 | 0.00072009 | 0.00014484 | 0 | 0/128 |
| target-U/unsloth | Stochastic counts | -0.003788573 | -0.003788610 | 5.0225e-06 | 6.6581e-09 | 0 | 0/128 |
| target-U/unsloth | Nearest counts | -0.003788573 | -0.003856242 | 0 | 0 | 0 | 0/1 |
| target-U/unsloth | Categorical, count cap | -0.003788573 | -0.003788610 | 0.00076784 | 0.00014948 | 0 | 0/128 |
| target-U/unsloth | Categorical, nearest cap | -0.003788573 | -0.003788610 | 0.00086129 | 0.00018618 | 0 | 0/128 |

The Qwen table reuses the registered 64 positions and three fixed menus. In the close target/naive pair, categorical sampling gives 37 and 38 reversals. The count writer has zero observed reversals; its analytic expected excess upper bound is 8.773e-8 nat per position. The other two count bounds are smaller. [Original count study](../../native-sufficiency/random-workload/RESULTS.md) · [Categorical controls](../../native-sufficiency/sample-workload/PROTOCOL.md).

## Estimator and verification

Write G for the mean native KLD contrast. Let m and v be the exact expectation and variance of a guessed contrast, with the teacher and both complete candidate arrays fixed. If G and m have the same nonzero sign, the one-sided Cantelli bound gives P(wrong) ≤ v/(v+m²) and expected excess ≤ |G|v/(v+m²). The reader selects the first file at ties. Deterministic records have their actual risk. These calculations use the complete offline inputs, and say nothing about model-to-model generalization. For the count method, the probability law fixes Q. For the categorical method it fixes K after the realized reference cap is set.

For count rounding, each independent coordinate contributes f(1−f)c²/Q² to the row variance, where f is the fractional part of Qp and c is the difference of the two midrange-centered candidate logits. For categorical sampling let M be the exact active mass, p the native teacher weights and u the difference of candidate logits. The independent K-draw variance per row is (M Σp u² − (Σp u)²)/K. The mean across n independent row streams has variance Σvᵢ/n². Integer dot products and fraction arithmetic preserve the dyadic inputs. The realized PCG64 sequences reproduce the finite experiment. The moment bounds assume ideal independent writer draws.

All 120 archived source rows were authenticated. Reapplying the pinned b13032 writer to each teacher reproduced its 40 native byte rows. Both candidates reproduced all 960 native binary64 score fields. An independent physical reader obtained the same reduced fractions for each of the four messages and eleven scopes using only candidate logits and the physical count/sample records. [Physical verification](verification.json).

Reproduce on the pinned Windows x64 UCRT with the existing local Flash source rows. No model forward or download is needed.

~~~powershell
python -B transfer.py
python -B measure.py
python -B physical_check.py
python -I -S -B report.py
~~~
