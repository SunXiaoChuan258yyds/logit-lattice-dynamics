# Two fixed phase probes on the Federalist packets

This retrospective diagnostic reuses the 48 essays, two positions per essay, four physical U4 packets per position, and all four budgets of the [registered panel](../../docs/ADVICE_PROTOCOL.md). Each method has at most seven reference bytes and may fetch at most two packed blocks. All three methods use the same clean reference row, shared-phase guarantee, numerical guard, index format and isolated reader.

| Checkpoint | Fixed probe selection | Decided / 384 | Coverage, essay 95% interval | Decided on ambiguous rows | Conditional coverage, essay 95% interval | Mean bytes per packet, all / ambiguous |
|---|---|---:|---:|---:|---:|---:|
| DistilGPT2 | Highest probabilities | 264 | 68.8% [59.4, 78.1] | 20/140 | 14.3% [3.2, 28.1] | 13.89 / 36.34 |
| DistilGPT2 | Phase thirds | 305 | 79.4% [73.4, 85.4] | 61/140 | 43.6% [34.7, 51.9] | 18.82 / 49.89 |
| OPT-125m | Highest probabilities | 265 | 69.0% [60.7, 77.1] | 25/144 | 17.4% [6.1, 29.7] | 14.25 / 36.33 |
| OPT-125m | Phase thirds | 297 | 77.3% [71.6, 83.1] | 57/144 | 39.6% [30.6, 48.3] | 18.22 / 46.92 |
| Pythia-1B | Highest probabilities | 185 | 48.2% [39.8, 56.5] | 25/224 | 11.2% [3.7, 19.4] | 21.82 / 36.70 |
| Pythia-1B | Phase thirds | 263 | 68.5% [61.7, 75.0] | 103/224 | 46.0% [37.0, 54.5] | 29.47 / 49.80 |

The primary budget was 0.01 nat. Every returned accept or reject agreed with full decoding. The remaining packets received an abstention. A reference row is ambiguous if two attainable phase states have different guarded budget labels. The registered budget-dependent selection decided 384/384 on each model, including all ambiguous rows, at mean one-shot costs of 21.90, 20.21 and 31.81 bytes. Abstention can make a fixed selection cheaper. These counts measure the coverage that each selection can certify. Selecting the actual classifier transition boundaries recovers the registered rule within the same family of coordinate queries.

The probability rule selects the two highest-probability coordinates with distinct attainable interior phase thresholds; probability ties favor the smaller token ID. The phase-thirds rule selects the distinct attainable thresholds nearest to 1/3 and 2/3 in that order. A distance tie favors the smaller threshold and an equal-threshold token tie favors the smaller token ID. When fewer thresholds exist, the rule uses all available ones. For each induced interval the reference compiler checks every attainable state. A unanimous label yields that label, and a mixed interval yields abstention. Neighboring intervals carrying the same output share one record. A constant output occupies one byte and needs no read. Two transitions require one header byte and two three-byte records. The reader fetches the indicated groups by file offset and reuses a block if both token addresses fall in it. No majority-prediction tag is used.

One-shot costs charge the stored index plus the physical bytes read from the original U4 payload; every packet stream matched its published SHA-256. The raw CSVs include the chosen token IDs, serialized indices, actual addresses and byte counts, packet digests, realized KL, decisions, and paired registered costs. The JSON includes results for 0.002, 0.03 and per-row midrange budgets, intervals for bytes and reads, and paired coverage and cost differences from the registered method. Each of 4,000 bootstrap draws resamples 48 essays with replacement using seed 917301; both positions and all packet draws stay together. Conditional intervals recompute the eligible denominator within each resample.

Run `python experiments/advice_baselines.py` from the repository root with the clean reference archives and original packets in `build/strong-cache`. [Estimates and essay intervals](simple-summary.json) · [DistilGPT2 records](simple-distilgpt2.csv) · [OPT-125m records](simple-opt-125m.csv) · [Pythia-1B records](simple-pythia-1b.csv)
