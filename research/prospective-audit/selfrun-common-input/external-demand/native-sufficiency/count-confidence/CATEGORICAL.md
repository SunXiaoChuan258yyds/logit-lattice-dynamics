# Decisions from a categorical cache

At the larger byte cap, the compressed categorical histograms certified a choice with excess below 0.0001 nat on all 14 fixed requests. They identified 13 strict winners. The independent-coordinate count cache identified all 14 strict winners in its own preregistered family. The categorical cache used 223,056 bytes for Qwen and 57,388 bytes for Flash, including its four-byte range field. For the closest Qwen pair, the categorical reader's simultaneous empirical Bernstein interval was [−0.00001246, 0.00067385] nat, rounded outward here. It certifies choice B at the requested tolerance. The interval includes a tie and both signs. [Registration](CATEGORICAL-PROTOCOL.md) · [Issued intervals and exact points](categorical-intervals.json) · [Retrospective validation](categorical-validation.json).

The table uses a single 95% family covering all 64 fixed archive/request combinations with both reported bounds. A cell gives strict winners / choices with excess strictly below 0.0001 nat. Every issued interval contained its realized native target. There were no incorrect strict decisions or above-tolerance releases in these physical files. Each Flash row includes a pooled request and ten overlapping document requests.

| Source | Physical cache | Charged bytes | Requests | Stratified Hoeffding | Empirical Bernstein |
|---|---|---:|---:|---:|---:|
| Qwen | histogram 310400 | 223,056 | 3 | 2 / 2 | 2 / 3 |
| Qwen | histogram 155200 | 162,241 | 3 | 2 / 2 | 2 / 2 |
| Qwen | histogram 77600 | 117,089 | 3 | 2 / 2 | 2 / 2 |
| Flash | histogram 310400 | 57,388 | 11 | 10 / 10 | 11 / 11 |
| Flash | histogram 155200 | 40,434 | 11 | 9 / 9 | 10 / 11 |
| Flash | histogram 77600 | 28,241 | 11 | 9 / 9 | 10 / 10 |
| Flash | 680 raw IDs per row | 62,252 | 11 | 0 / 0 | 3 / 3 |
| Flash | 483 raw IDs per row | 44,532 | 11 | 0 / 0 | 2 / 2 |

The original high/low caps were 243,836 / 194,194 bytes for Qwen and 62,336 / 44,601 bytes for Flash. Each first histogram at rate 310400 fits its source's larger cap. Rate 155200 fits each smaller cap. At those smaller caps empirical Bernstein releases 13/14 choices and certifies 12/14 strict winners. The 18-bit list caches sample only 27,200 and 19,320 tokens over the 40 Flash rows. The two corresponding histogram caches encode 12,407,041 and 6,203,522 draws. Full sample counts can be stored as token multiplicities when the same token appears repeatedly. The earlier 128 seeded high- and mid-rate histogram runs selected each true pooled Qwen winner and every Flash request. A point estimator can select the true winner even when its degrees of uncertainty make the interval reader abstain. [Qwen histogram results](../sample-workload/multinomial/results.json) · [Flash histogram results](../../flash-next/count-transfer/multinomial/results.json).

Each categorical message contains its own upper endpoint of active native log probabilities, exact row masses, draw counts and samples. The reader computes each contrast over the full candidate vocabulary and checks the signed machine-arithmetic error bound from the original logits. The standalone reader accepts one augmented file and two future candidate forward manifests. The batch replay shared candidate reads across all eight archives. Its 194 audited data inputs comprise eight messages and 186 candidate files or indexes. It opened no original count message, teacher row or truth receipt. A separate validator compared all 64 point estimates as exact rationals to the independent physical-file checks and matched all 64 numerical guards to the earlier study. [Reader](categorical_reader.py) · [Individual-file check](check_categorical.py) · [Numerical guard](proof.tex).

For each request the stratified Hoeffding bound uses the full within-row range. The empirical Bernstein bound uses the ordinary sample variance of the weighted and centered token contrasts over all draws. Both are computed from counts without expanding the samples. The independent, non-identically distributed form of Theorem 11 permits distinct row distributions. The 95% coverage statement concerns the ideal independent writer law for a fixed teacher and fixed future menus. The first seeded records give a reproducible execution. The 64 realized coverages are correlated. The joint family allows choosing among these three predeclared rates or between the two bounds after inspecting sizes. It does not assert coverage conditional on a particular compressed length. A new candidate compared adaptively with these outputs, a deterministic nearest fallback, or simultaneous selection between these and the separately calibrated original count intervals requires its own guarantee. [Maurer and Pontil (2009), Theorem 11](https://www.learningtheory.org/colt2009/papers/012.pdf#page=4).

Run these commands from this directory with the archived candidate forwards, the pinned native runtime and NumPy. The first command rebuilds all eight range-augmented files and verifies byte recovery of the original messages. The third uses the held-out scores after the intervals are written.

```console
python -B categorical_wire.py
python -B categorical_reader.py
python -B categorical_validate.py
python -B check_categorical.py
python -B categorical_reader.py --native-pair qwen-310400.catcert A-forward.json A-array-folder B-forward.json B-array-folder
```
