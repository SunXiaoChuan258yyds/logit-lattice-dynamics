# Four held-out contexts

Two of four new authentic teacher packets admitted opposite material preferences in the registered search. Both signs of the KL difference had to exceed 0.0001 nat in magnitude at admissible terminal states on the same fixed output head. The released qeval writer reproduced the full 1,540-byte native target on both sides. The public registration predicted at least one qualifying packet. The original LAMBADA-1790 case contributed zero trials to this denominator. [Public registration](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/tree/70f8b268b543deefa6a835fdbd8cde33dd23f74a/research/prospective-audit/reachability-holdout)

| Source row | Original KL difference | Exact packets / 56 | Exact packets inside RMS / 56 | Lowest admissible difference | Highest admissible difference | Both signs beyond tolerance |
|---|---:|---:|---:|---:|---:|---|
| LAMBADA 5003 | +0.00215903 | 24 | 20 | −0.00353140 | +0.01018446 | Yes |
| LAMBADA 1420 | +0.01924186 | 24 | 20 | +0.01454757 | +0.02302459 | No |
| WikiText 1733 | +0.01528547 | 32 | 27 | +0.01458550 | +0.01610634 | No |
| WikiText 1087 | +0.00096573 | 22 | 17 | −0.00683911 | +0.01477534 | Yes |

KL differences are teacher-to-Bartowski minus teacher-to-mradermacher. All four native teacher rows originally favored mradermacher. Each qualifying pair held both native candidate rows fixed. The search enumerated 224 grid entries, including the two sign labels at zero length in each inward slice. It used each registered guard count, direction, length and inward amount as specified. The table gives extrema over all complete matching trials with squared RMS radius strictly below 576. The result does not assert a population incidence or a pair of discrete text inputs. [Full numerical results](results.json) · [All 224 trials](trials.json)

For WikiText 1733 the output record alone gives the outward enclosure [0.00195494995, 0.03662795422] nat under the stated rounded-probability model. Reallocating the tail cannot produce the negative material decision anywhere in this relaxation. For LAMBADA 1420 the analogous enclosure is [−0.14650174, 0.18522901]. Its one-sided observed range therefore establishes a finite-search failure. The calculation bounds each retained log-probability by its binary32 rounding cell, bounds the stored tail mass, and caps each unretained probability by the upper cutoff. It relaxes the coupling of head and tail extrema, then includes certified candidate log-partition intervals. A second implementation optimized the coupled grouped linear program and checked that its numerical extrema lie inside the reported enclosure. [Independent replay and bounds](verified.json)

The preceding cell enclosure assumes that the mathematical head log-probabilities and remaining mass each round to the corresponding recorded fields. This is a conditional interpretation of the historical native packet. Its FP32 writer receives already rounded top log-probabilities and recomputes the tail from their exponentials. Consequently, its stored tail need not be the correctly rounded residual of an ideal full-precision distribution. An exclusion that applies directly to the native pipeline needs allowances for log-probability computation and a bound independent of the stored tail field. The physical search and eight packet replays only compare actual emitted bytes.

The 12 native text outputs and four separately captured terminal vectors are bound in the [capture receipt](capture.json). The [data directory](data) also contains four native sparse packets and eight binary64 endpoint vectors in model coordinate order. A fresh verifier read all eight endpoints, checked each output hash and all 1,540 bytes, and enclosed each signed KL difference independently. It also checked every grid coordinate, the 16-step limit and the two search denominators.

```powershell
$d = "research/prospective-audit/reachability-holdout"
& ../qeval-env/Scripts/python.exe -B "$d/holdout_verify.py"
```

A separate head-only calculation drops the tail word and permits every retained true log probability to differ from the recorded value by 0.0001. It gives the outward interval [0.0016824009, 0.0369005482] nat for Wiki-1733. Unit mass and the top-128 cutoff bound the missing mass and each missing coordinate. This exclusion uses no extra tail measurement. [Independent calculation](head_only.py) · [Exact reported bounds](head-only.json)
