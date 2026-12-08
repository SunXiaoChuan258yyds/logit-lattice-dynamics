# Categorical teacher sampling under two hard byte caps

On the closest of three previously measured public Qwen menus, categorical sampling reversed the exact native choice in 37 of 128 writes under a 243,836-byte cap and in 38 under a 194,194-byte cap. The two wider menus retained their native choices in all 128 writes at both caps. Each menu uses the same 64 positions, grouped as four positions in each of 16 chunks. The exact mean native contrasts (first file minus second, in nats) are +0.000292364318, −0.003428744534, and −0.003788573407. There were no ties. All observed reversals exceed the 0.0001-nat regret threshold. These are writer repetitions on a fixed workload.

| Byte cap | IDs per row | Matched files | Mean absolute error (nat) | Conditional SD (nat) | Strict flips / 128 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 243,836 | 1,681 | target / naive | 0.000529901 | 0.000707799 | 37 |
| 243,836 | 1,681 | target-B / bartowski | 0.000503502 | 0.000641961 | 0 |
| 243,836 | 1,681 | target-U / unsloth | 0.000594646 | 0.000767839 | 0 |
| 194,194 | 1,336 | target / naive | 0.000629833 | 0.000793946 | 38 |
| 194,194 | 1,336 | target-B / bartowski | 0.000589219 | 0.000720095 | 0 |
| 194,194 | 1,336 | target-U / unsloth | 0.000685811 | 0.000861293 | 0 |

The candidate-independent writer samples with replacement from the exact active native teacher mass on each row. It packs every token ID into 18 bits, includes the exact row masses, source digest and row directory, and appends a SHA-256 footer. Every larger-budget realization used 243,736 bytes and every smaller-budget realization used 194,008 bytes. We serialized and hashed all 256 files and retained both first files. The matching SHA-256 digests of the first larger and smaller archives are `ead916110a4180da971a25e4937a85883d5cca2650c82a9b160794206bd16817` and `5ca15b526cbb870faeb747aef5a1ce7f9c151907e07ede0c055fb6a36a6e7678`. Both budgets share replicate seeds, and the smaller uses the prefix from each row. The physical reader independently reproduced the six first-file contrasts as identical reduced fractions, using the full candidate arrays and original scalar normalizers. Its first invocation encountered a Python 3.10 compatibility error in the file hashing routine. The reader now streams SHA-256 with the standard library and the complete rerun passed.

The exact conditional variance of a pair contrast comes from independent within-row draws of the candidate logit difference under the normalized active teacher weights. It includes covariance from sharing the teacher samples across candidates. Conditional SD refers to ideal random coins. The tiny linear-expectation offsets from the machine scalar targets are respectively +1.26e−8, +7.99e−9, −3.61e−8 nat. The seeded empirical contrasts, rank-4 and rank-125 limits, block breakdowns, analytic variance and exact first-file results are recorded in [results.json](results.json). The registration predates these new draws. The exact target contrasts and historical count controls were known. The experiment adapts the idea of caching sampled teacher tokens to an archive-based menu selection task. [Registered design](PROTOCOL.md) · [Sparse Logit Sampling](https://aclanthology.org/2025.acl-long.885/).

## Weight-count comparison

The original stochastic-count experiment gave mean absolute errors of 0.000003582, 0.000003825, and 0.000004036 nat, with zero reversals, across its 128 unrestricted variable-size writes. Re-encoding those exact seeds with the original writer yielded 243,361–244,961 bytes (median 244,030). The first 243,836-byte result matched the retained original byte for byte. Only 26/128 fit the larger cap and 0/128 fit the smaller cap. The original deterministic nearest-count archive uses 194,194 bytes and gives absolute errors of 0.000045396, 0.000031650, and 0.000067669, with the correct choice on all three menus. [All old writer lengths and hashes](count-size-audit.json).

After seeing the sizes, we also evaluated a capped count control that emits the original stochastic archive when it fits and the existing nearest archive otherwise. Both use the existing count reader and its paid rule byte. Its larger-cap errors were 0.000036858, 0.000026118, and 0.000054681 nat for the three menus. It emitted the nearest file on 102/128 writes. The smaller cap selected the nearest file for all 128 writes. Neither cap produced a reversal. Its law differs from the unconditioned stochastic writer, since the selection depends on encoded size. The comparison is conditional on these known source rows and the availability of a feasible nearest archive. [Capped decisions and actual wire digests](count-fallback.json).

## Replay

Run the following commands from this folder. The first requires only the checked files and Python's standard library. It checks the budget identities, native truths, both first-file digests, block averages, analytic scaling, empirical errors, unconditional writer sizes and capped fallback. To regenerate the physical experiment, the remaining commands need the previous experiment's pinned Windows native runtime, verified native source rows, NumPy and six candidate array sets.

~~~powershell
python -I -S -B -X utf8 replay.py
python -B sampler.py
python -B study.py
python -B read_samples.py
python -B count_size_audit.py
python -I -S -B -X utf8 count_fallback.py
~~~

The study estimates the three specified loss differences. Absolute native KLD, other scalar diagnostics, training quality, and unseen menus require different evidence.
