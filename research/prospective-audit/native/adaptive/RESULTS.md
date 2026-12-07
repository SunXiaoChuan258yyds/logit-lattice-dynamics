# Document-level refinement on the two observed libraries

This analysis was specified after the uniform eight-bit certificates had been inspected. The fixed choices come from the previously sealed uniform top-512 predictions. No dense teacher outcomes enter the experiment. Every cell has 24 documents, four scored rows per document and the same excess-risk tolerance of 0.0001 nat per row.

Each strategy starts with the actual four-bit prefix. Each cell below reports the mean of 1,000 seeded runs. Entries after the initial column give **additional / total** reader bytes; means are rounded to the nearest byte for display. A single horizon selected by the uniform baseline and the optimum comparator are included.

| Cell | Initial 4-bit bytes | Stage-major | Two blocks | Document-major | Equalizing mixture | Uniform stage | Hindsight minimum |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pythia / GUM | 2,415,404 | 2,385,667 / 4,801,071 | 2,385,064 / 4,800,468 | 6,677,202 / 9,092,606 | 2,767,223 / 5,182,627 | 2,414,592 / 4,829,996 (8 bits) | 2,364,288 / 4,779,692 |
| Pythia / SimpleWiki | 2,415,404 | 1,954,411 / 4,369,815 | 2,231,787 / 4,647,191 | 6,199,867 / 8,615,271 | 2,373,443 / 4,788,847 | 2,414,592 / 4,829,996 (8 bits) | 1,760,640 / 4,176,044 |
| Granite / GUM | 4,817,708 | 1,944,721 / 6,762,429 | 3,123,356 / 7,941,064 | 8,649,640 / 13,467,348 | 2,711,411 / 7,529,119 | 2,408,448 / 7,226,156 (6 bits) | 1,705,984 / 6,523,692 |
| Granite / SimpleWiki | 4,817,708 | 2,151,547 / 6,969,255 | 3,416,885 / 8,234,593 | 9,470,018 / 14,287,726 | 2,987,780 / 7,805,488 | 2,408,448 / 7,226,156 (6 bits) | 2,007,040 / 6,824,748 |

Each oracle allocation is feasible after upward rounding to integer ticks. Independent integer knapsack verification excludes all smaller costs in these four cells through the stored directional exclusion or the separately recorded exhaustive budget checks. The comparison concerns exactly this sufficient certificate on the observed library. The four hindsight minima are 47, 35, 17 and 20 units; one unit is the cost of acquiring the next two bits for one entire document. Neither the unit counts nor the 1,000-run mean estimates a population-generalization cost.

| Cell | Incumbent | First seeded mixture, actual acquisitions | Ranges | Added / total bytes | Offline bytes read to build response table | Full source table generation (s) |
|---|---|---|---:|---:|---:|---:|
| Pythia / GUM | mradermacher-165563a1 | 24 at 6 bits, 23 at 8 bits | 48 | 2,364,288 / 4,779,692 | 27,771,868 | 82.5 |
| Pythia / SimpleWiki | mradermacher-165563a1 | 24 at 6 bits, 15 at 8 bits | 40 | 1,961,856 / 4,377,260 | 27,771,868 | 71.6 |
| Granite / GUM | unsloth-9a5a78f4 | 19 at 6 bits | 20 | 1,906,688 / 6,724,396 | 55,398,364 | 100.0 |
| Granite / SimpleWiki | unsloth-9a5a78f4 | 22 at 6 bits | 23 | 2,207,744 / 7,025,452 | 55,398,364 | 112.7 |

The first seeded draw selected the stage-major component in every cell because the generator was reset to the same seed. Every listed request was issued against the progressive file, with one initial contiguous range and one range per full-document increment. A separate scorer recomputed the certified upper bounds from the bytes returned by each request; its stop, integer upper scores and byte counts matched the lookup simulation. These are logical byte ranges requested from an ordinary file; device-sector and operating-system cache behavior was not measured. Candidate arrays and common metadata are side inputs.

The equalizing mixture spent more added bytes than stage-major in all four cells. It exceeded even the full uniform stopping-stage cost in three cells. Its worst-case competitive bound of 19 is consistent with these results and gives no empirical ranking of policies. The initial full teacher write, production of all progressive bit planes, and offline generation of every simulated response are separate expenses. The actual replay did not consult the future response table; the proof metadata in archived manifests was not used to select a document.

Prediction and per-cell evidence are in evidence/. The per-level timing here includes normalization, input checks, scans of each allowed prefix and the fixed-incumbent upper bound against each rival at each row. The cost histograms, medians, 90th percentiles, oracle budget witnesses, purchased document IDs and offsets are retained in the JSON records.
