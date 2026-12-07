# A fixed cache for a future library

The row-level question grants the exact observed head, its identities, and the remaining total mass. A deterministic encoder sees the row before the two candidate files arrive. A candidate pair may be any two strictly positive distributions whose log likelihood ratio has oscillation at most one nat. The tolerance is 0.0001 nat per position. A fixed-length bit budget must suffice for **every** such candidate and every compatible teacher. A reader may instead be scored by expected regret over its own randomized file choice. [Proof and limitations](theorem.tex) · [Independent audit and closest theorems](AUDIT.md)

| Released panel | Positions | Deterministic lower-median bits | Randomized lower-median bits | Positive lower bounds, deterministic / randomized |
|---|---:|---:|---:|---:|
| Pythia-160M (GUM and SimpleWiki) | 192 | 47,369 | 45,430 | 183 / 183 |
| Granite-350M (GUM and SimpleWiki) | 192 | 82,132 | 68,971 | 175 / 174 |
| Qwen-0.8B (SimpleWiki) | 96 | 209,538 | 180,843 | 85 / 83 |

These are lower bounds for future arbitrary two-file queries on **one row**. Neither a pooled document guarantee nor the required storage for one particular release pair follows by adding rows. A fixed library whose candidates have a common conditional tail law can need zero supplementary bits. The color threshold assumes a deterministic encoder. An encoder using shared public randomness can improve the randomized no-message risk with one bit. The paper specifies these quantifiers.

The empirical calculation uses physical top-512 packets containing exact floors of head probabilities on the grid 2⁻⁴⁰. For each row the stored integers supply a closed interval for tail mass and the smallest retained probability. The lower-median column uses the smaller middle order statistic. The program chooses s=floor(k/2) in the count from the appendix, uses the elementary central-binomial lower bound 2ᵏ/(k+1), and bounds each binary logarithm of a ball count upwards in integer arithmetic. Rows outside the needed inequalities receive zero as a trivial lower bound. This is a retrospective description of the scales of three existing panels. The fixed intervals, the two aggregate ticks per row and input hashes are in [row-limits.json](row-limits.json).

From the repository root run `python -B research/prospective-audit/native/universal_tail/limits.py`. With the raw inputs restored in their release layout, append `--raw-root ../` to derive and check every row aggregate from the three original packets. The exact threshold for the discrete uniform subset family follows from the classical Kneser coloring. The application here builds positive normalized softmax candidates attaining the decision constant and extends the coloring to all continuous capped tails. [Lovász, 1978](https://doi.org/10.1016/0097-3165%2878%2990022-5) · [McCammond and Ziegler, 2000, §5](https://web.math.ucsb.edu/~mccammon/papers/borsuk.pdf#page=4)
