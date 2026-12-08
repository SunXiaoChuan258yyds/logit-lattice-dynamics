# Calibrating catalogue score differences

In the fixed six-file schedule, the combined 8-bit reader certified 295 of 343 Smol menus and 120 of 125 Qwen menus. The original direct reader certified 277 and 96. At 4 bits the same six probes certified exactly the eight menus composed entirely of queried files. These are retrospective counts on shared files and the original 24 rows per family. The protocol was locked after the earlier census and width comparison were known, before the calibration calculations. [Frozen protocol at Git commit `fae25a2`](PROTOCOL.md)

| Family, packet | Direct | Combined, 0 files | 1 file | 2 files | 3 files | 6 files |
|---|---:|---:|---:|---:|---:|---:|
| Smol, 4-bit | 0 | 0 | 0 | 0 | 1 | 8 |
| Smol, 8-bit | 277 | 277 | 277 | 277 | 283 | 295 |
| Qwen, 4-bit | 0 | 0 | 0 | 0 | 1 | 8 |
| Qwen, 8-bit | 96 | 96 | 96 | 96 | 103 | 120 |

Calibration alone certified 0, 0, 0, 1 and 8 menus at those file counts in both families. For 8-bit Smol, the three- and six-file combined readers certified 6 and 16 menus outside the union of the direct and calibration-only releases. Qwen gained 7 and 20 outside that union. Every certified action in all configurations was adequate. Every fixed-schedule certified menu admitted exactly one candidate.

The query order was block starts 0, 10, 20, 1, 11, 21 on Smol and 0, 8, 16, 1, 9, 17 on Qwen. Each additional file contributes 24 scored rows from 12 documents. Counting each family-wide packet once gives 590,544 / 1,180,368 teacher bytes on Smol and 1,823,952 / 3,647,184 on Qwen at 4 / 8 bits. Calibration alone has zero native packet bytes. Probe counts measure evaluations in the score-difference observation model. The simulation reuses archived scores. It provides no timing or encoded byte cost for returning those scores.

## Choice of two files

Every unordered choice of two files was evaluated, including within-stratum pairs. The table gives numbers of certified menus. The maximum describes hindsight selection over the full family.

| Family, width | File pairs | Minimum | Median | Maximum |
|---|---:|---:|---:|---:|
| Smol, 4-bit | 210 | 0 | 0 | 1 |
| Smol, 8-bit | 210 | 277 | 277 | 286 |
| Qwen, 4-bit | 105 | 0 | 0 | 0 |
| Qwen, 8-bit | 105 | 96 | 96 | 103 |

## Independent closure calculation

Write $D_{ij}$ for the original closed upper bound on $L_i-L_j$. An edge goes from $j$ to $i$. Suppose a queried score has endpoints $l_a,h_a$ relative to a common origin. Add an auxiliary vertex with edge of weight $h_a$ to $a$ and return edge of weight $-l_a$. Eliminating that vertex gives upper bound $h_a-l_b$ on every queried difference $L_a-L_b$. All cycles have nonnegative total weight because the dense scores satisfy the constraints. A shortest path can therefore be chosen simple. It either avoids the auxiliary vertex or crosses it once. Thus the new bound for nonempty $S$ is

$$
D'_{ij}=\min\!\left(D_{ij},
  \min_{a\in S}(D_{ia}+h_a)+\min_{b\in S}(D_{bj}-l_b)\right).
$$

For one queried file $a$, the additional term is $D_{ia}+D_{aj}+h_a-l_a\ge D_{ij}$ by the triangle inequality. For the empty query set the original closure applies. The initial all-pairs closure costs $O(N^3)$ arithmetic operations over $N$ files. The update costs $O(N|S|+N^2)$, first computing the two vectors, then their sum for each ordered pair. Bounds are optimal over the stated system of score differences. For a fixed $j$ from which all vertices are reachable, assigning $L_i=D'_{ij}$ attains each individual bound from $j$ and respects every difference constraint by the triangle inequality. Additional teacher information can further restrict the attainable scores.

The replay computes Floyd–Warshall on the explicit pair constraints independently of the auxiliary-vertex formula. Both methods use exact integer multiples of the smallest binary64 unit and agreed on every matrix entry for every fixed configuration and all 630 two-file/width comparisons. The audit checks every finite off-diagonal bound against the outward dense score-difference enclosure and checks the registered threshold on each admissible action. The archived point estimates were also independently compared to all fixed-schedule admissible action masks.

## Reproduction

From this directory run `python -I -B replay.py --out results.json`. The standard-library replay checks its protocol and input hashes, then reproduces the result file byte for byte. The protocol digest is `d9a00b14f05b664272cd4ce60ba71867607239decf8964f70aa1b47334f0cb5a`. The [results](results.json) record the ordered candidate catalogue, budget-specific counts, the exhaustive two-file histograms and all fixed-policy decisions. Menus are enumerated in early, middle, late Cartesian order, with ascending block starts within each class. Each hexadecimal admissibility digit has bits 0, 1 and 2 for early, middle and late. The corresponding issued-choice digits are 0 for abstention and 1, 2 and 3 for the three roles. All candidates' dense enclosures are used for validation. Only the selected files' recorded intervals enter the calibration constraints.
