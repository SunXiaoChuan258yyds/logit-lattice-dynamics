# Whole-file Zstandard sensitivity

| Input | NKARCH1 | Zstd 3, native byte order | Zstd 3, row byte planes | Smallest option |
|---|---:|---:|---:|---|
| lossless | 665,913,799 | 884,672,945 | 1,040,106,988 | NKARCH1 |
| effective | 371,879,241 | 494,188,895 | 617,310,225 | NKARCH1 |

The best ordinary compression of the complete original is **884,672,945 bytes**, 512,793,704 bytes larger than the NKARCH1 effective file. Across all three representations in each class, charging one format-choice byte gives 665,913,800 lossless bytes and 371,879,242 score-preserving bytes, a saving of 44.155% on complete scans. With those two sizes the strict conversion payback is 4 scans from compressed input and 45 from raw input. Conditional on two separate scans, converting from the complete compressed file changes total traffic by -449,723,926 bytes saved.

The native and canonical inputs each contained all 25,500 rows. Every Zstandard output was a physical single frame. All four inverse streams, including inverse byte shuffling where appropriate, matched the independently verified native or canonical SHA-256. Timings include NKARCH1 decoding and both encoders together in a single source pass. The single frame requires preceding compressed data to reach an arbitrary late row. This is a post hoc robustness check added after encoding the first seven native chunks. [Supplement registration](ZSTD-PROTOCOL.md), [sizes, digests and timings](zstd.json).

For the three published executions of two distinct candidates, a further retrospective sensitivity gives -155,689,368 bytes saved if each executes one separate complete scan after conversion from the best compressed input, or -12,154,504,388 bytes if conversion reads the native input separately. Writing either service once from the same raw input and scanning it three times gives +1,176,138,232 bytes saved. Actual disk-read counts are unobserved. [Source run inventory](../DEMAND.md).
