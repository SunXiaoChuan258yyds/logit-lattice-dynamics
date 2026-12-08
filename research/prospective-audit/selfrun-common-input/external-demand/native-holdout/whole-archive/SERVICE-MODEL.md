# Three historical scans and the starting file

The original jobs consumed a literal native reference. The previous separately registered scenarios instead include an operator who already owns a byte-faithful compressed file. For clarity the same size measurements support the following distinct comparisons. Let R be the literal file size, F the full compressed size and E the compact size. Each unit read or written costs one logical byte, with no fixed per-file, elapsed-time or disk-cache charge. Each policy serves the same K complete requests through an integrated reader.

| Starting inventory and policy | Total bytes |
|---|---:|
| Raw file, serve it on every request | KR |
| Raw file, serve its first read and write a full packet, then serve that packet | R+KF |
| Raw file, serve its first read and write an effective packet, then serve the effective packet | R+KE |
| Existing full packet, continue serving it | KF |
| Existing full packet, read it in a separate conversion job, write the effective packet and service all requests from it | F+(K+1)E |
| Existing full packet, serve its first required scan while writing the effective packet | F+KE |

The three actual runs fix K=3. Host cache misses, storage prices, transfer tariffs and whether a compact reader was deployed were not recorded. The alternative raw-start policies in this note were spelled out after at least 70 of the 100 chunks had been processed. They are an accounting sensitivity analysis, separate from the locked 16-row size forecast and the later three-run forecast. The most relevant general-purpose comparison for a sequential workload permits a single whole-stream Zstandard frame for both the original and the effective file, and charges a format byte. Row-addressable sizes answer a separate service contract. [Recorded demand](../halocline-runs/README.md) · [Four actual streaming controls](ZSTD-PROTOCOL.md)

Run `python -I -S -B service_costs.py --predicted` for the pre-reveal input sizes, or omit the option for the final measured costs.
