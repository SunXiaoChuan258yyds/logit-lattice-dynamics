# A two-metric release decision

FastLocalExperts selected an 88.87 GB production file using per-text KLD, top-1 agreement and further checks. Its two primary KLD thresholds were two combined standard errors (approximately +0.0078 nat). The agreement threshold was a decline of at most half a percentage point. One rejected candidate lost 0.024 nat and 1.63 points on the first text. The released configuration served three public benchmarks. The author did not publish every acceptance input; the separate neutral 16-file by 3-text tables record 48 measurements. [Fixed primary sources and inspection limits](../sources/grouped-decisions/SOURCE-NOTE.md)

For the separate neutral table we applied a fixed 0.0078 nat and 0.5-point allowance relative to UD-IQ4_XS. Giving each printed number half a unit of rounding uncertainty settles 44 of the 45 non-self comparisons from the public table alone. Five pass, 39 fail and FLE-IQ3_M on K remains open. Its KL difference can be 0.006–0.008 nat at the printed precision. The accompanying prose also reports a +0.007 contrast. If that number was rounded directly from a more precise contrast it would imply a pass. The card does not specify whether it simply subtracts the displayed means. The 5/39/1 count uses only the separately printed table cells. These are descriptive bounds on published sample means. The operating rule used a sample-dependent two-standard-error allowance. [Public-table replay](public_thresholds.py) · [All rational bounds](public-thresholds.json)

The neutral evaluator used upstream commit `a8c9a4e7ccba890d6a2644a235492f836a7371c3`. The reference writing, KL/first-maximum rule and numerical reductions in `tools/perplexity/perplexity.cpp` match the paper's pinned upstream source. The later file respects an additional limit on scored chunks. The release decision F/E/V used a production decoder configuration. [Scorer source audit](OPERATOR-SCORER.md)

The retrospective numerical test on 16 other WikiText blocks used the 96 previously sealed KLD intervals, the fixed value 0.0078 and exact agreement on the registered positions. Of 96 requests, KL alone certified 89 passes and 7 failures, with 0 unresolved. With both requirements, 63 passed and 33 failed. Adding top agreement changed 26 KL-only passes. All issued joint answers agreed with the exact ledger. No real operational deployment of this local policy was observed. At 32 positions the smallest nonzero net agreement change is 3.125 percentage points; over all 512 it is 0.1953125 percentage points.

The native 512-position construction gives equal- and unequal-peak KLD values 0 and 571137/2^45. The same quantized rows therefore admit every bounded KL choice with no message, while all ordered top-agreement gates at a fixed nontrivial threshold require 9,176 deterministic bits. A named reference changes the response classes to Hamming balls. There are 9,147 worst-case bits for a fixed comparator and the half-percentage-point gate. Bartowski matched 484 of 512 real teacher IDs. Given this count and comparator stream, 655 bits suffice and are necessary for always answering against that comparator. The complete checked representation including count and hashes occupies 196 bytes versus 1,227 bytes for the unconditional stream; obtaining the baseline outputs from scratch is a separate cost. [Proof](gate.tex) · [Independent check](INDEPENDENT-CHECK.md)

From this directory, run the compact checks with Python 3.10 or later:

```text
python -I -S -B public_thresholds.py
python -I -S -B replay.py
python -I -S -B check_family.py
python -B fixed_reference.py
```

Full candidate-side reconstruction from the stored arrays, teacher segments, NumPy, pinned b13032 source and Zig toolchain uses `python -B measure.py` and `python -B native_family.py`. The first-top records are written before this script opens the candidate arrays. These tests reuse previously revealed results; the original 16-block KLD predictions were committed before native scoring. [Design](DESIGN.md) · [All 96 judgments](results.json)
