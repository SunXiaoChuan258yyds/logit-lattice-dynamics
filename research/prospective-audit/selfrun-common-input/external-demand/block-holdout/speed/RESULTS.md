# Measured optimized services

The compiled certificate preserved every registered rational point estimate, finite-machine guard and both interval endpoints checked on the four formal blocks. The two KLD-only services each reproduced 1,152 native binary64 scores in every pass, including the repeatedly requested Unsloth candidate across the two sessions. Records include a warmup and six timed orders. No fast-grid fallback occurred. The four formal blocks were 21, 292, 314 and 4. Their local winners were already known from the original decision experiment.

| Two actual sessions on four blocks | Certified original-count buyer | Direct native KLD only | Stored active native KLD only |
|---|---:|---:|---:|
| Median wall seconds | 3.232 | 2.869 | 2.827 |
| Median process CPU seconds | 3.219 | 2.820 | 2.797 |
| Teacher bytes requested | 1,255,052 | 127,141,888 | 36,128,400 |
| Common candidate bytes requested | 1,144,263,168 | 1,144,263,168 | 1,144,263,168 |
| Teacher file opens | 8 | 8 | 8 |
| Candidate file opens | 36 | 36 | 36 |
| Response bytes | 299 | 299 | 299 |

The certified service took longer in all six paired comparisons with either exact implementation. Median paired wall overhead was 0.396 s over literal native scoring and 0.404 s over precomputed sparse native scoring. The corresponding CPU overheads were 0.398 s and 0.422 s. Stored native active coordinates and exact weights sped direct scoring without changing its decisions. The three implementations performed the same candidate I/O, and selected filenames matched on this frame. The certified service also computed the original confidence intervals.

Preparing the count messages required reading 63,570,944 literal bytes and writing 627,526 bytes across these four blocks, measured at the original first write in 2.504 wall seconds. Preparing the exact sparse files required reading the same literal bytes and writing 18,064,200 bytes in 0.189 s during this follow-up. Consolidating the separate public byte ranges into the contiguous literal timing inputs read and wrote 63,570,944 bytes each in 0.215 s. The input packing and count writing occurred at different times.

If the contiguous native file is already available, one fresh full read costs 63,570,944 bytes directly, versus 64,825,996 bytes to build and read the certified files or 99,699,344 bytes to build and read the sparse native files. For two distinct full read requests those payloads are respectively 127,141,888, 65,453,522, and 117,763,544 bytes. Existing paid counts and repeated identical queries have different accounting. The actual from-cache times in the table exclude preparation.

The development profile of the original reader's single October request on block 82 measured 3.406 s under cProfile. Its 96 row/pair calculations took 3.199 s cumulatively, including 0.955 s in exact split-digit squared norms, 0.621 s in 192 tick conversions and 0.302 s across 192 native normalizations. These operations repeatedly scanned full candidate vectors. Python count decoding and paid-dot iterations also appear in the profile. The compiled implementation shares normalization and per-candidate error bounds and uses a single exact fixed-grid contrast pass per pair. Runtime was measured on a different four-block frame from the original formal timing. No paired cross-frame speedup estimate is claimed.

The standard-library command `python -I -S summarize_speed.py` reconstructs the table from the recorded permutations and first-write receipts. Both timing studies recorded process CPU and elapsed time. Their optional host-wide load sampler returned unavailable on this Python installation, so background activity cannot be quantified from those receipts. The source-specific arithmetic, fallback and finite-word checks are described in [the implementation notes](README.md).
