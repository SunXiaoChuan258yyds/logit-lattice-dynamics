# A paid pilot before fourteen separate reference requests

On the new devvexus web reference, the existing-directory certificate chose **convert** after 256 full packets. The pilot cost **8,814,275 bytes**. The sealed decision changed total traffic by **+470,542,639 bytes saved** versus waiting for the first required scan to reveal the exact canonical size. The registered primary prediction was **missed**. The charge relative to a free oracle was 8,814,275 bytes. The zero-pilot three-scan threshold chose conversion and saved 5,651,306,766 bytes. [Registered design](PROTOCOL.md), [pre-census compressed-stock decisions](devvexus-indexed-seal.json).

The original, complete lossless and canonical files measured 16,210,852,884, 1,059,690,030 and 580,333,116 bytes respectively. Two complete physical restores matched their independent SHA-256 targets. All 32,640 positions and every prior pilot observation were checked against the census. [Census and physical serving bytes](census.json), [public workload evidence](SOURCES.md).

| Archive | Starting stock | Reads | Method | Action | Rows | Pilot bytes | Net versus waiting | Regret to oracle |
|---|---|---:|---|---|---:|---:|---:|---:|
| devvexus | native | 14 | certificate | convert | 8 | 4,235,348 | +15,626,284,420 | 4,235,348 |
| devvexus | native | 14 | mean32 | convert | 32 | 16,154,900 | +15,614,364,868 | 16,154,900 |
| devvexus | native | 3 | certificate | convert | 8 | 4,235,348 | +15,626,284,420 | 4,235,348 |
| devvexus | native | 3 | mean32 | convert | 32 | 16,154,900 | +15,614,364,868 | 16,154,900 |
| devvexus | indexed | 14 | certificate | convert | 256 | 8,814,275 | +470,542,639 | 8,814,275 |
| devvexus | indexed | 14 | mean32 | convert | 32 | 1,650,642 | +477,706,272 | 1,650,642 |
| devvexus | indexed | 3 | certificate | wait | 256 | 8,814,275 | -8,814,275 | 387,194,987 |
| devvexus | indexed | 3 | mean32 | convert | 32 | 1,650,642 | +376,730,070 | 1,650,642 |
| devvexus | build-index | 14 | certificate | convert | 256 | 9,206,032 | +470,150,882 | 9,206,032 |
| devvexus | build-index | 14 | mean32 | convert | 32 | 2,042,399 | +477,314,515 | 2,042,399 |
| devvexus | build-index | 3 | certificate | wait | 256 | 9,206,032 | -9,206,032 | 387,586,744 |
| devvexus | build-index | 3 | mean32 | convert | 32 | 2,042,399 | +376,338,313 | 2,042,399 |
| devvexus | full-with-native-probes | 14 | mean32 | convert | 32 | 16,154,900 | +463,202,014 | 16,154,900 |
| devvexus | full-with-native-probes | 3 | mean32 | convert | 32 | 16,154,900 | +362,225,812 | 16,154,900 |
| ttindall | indexed | 3 | certificate | wait | 256 | 7,012,527 | -7,012,527 | 223,202,402 |
| ttindall | indexed | 3 | mean32 | retain | 32 | 1,621,016 | -1,621,016 | 217,810,891 |
| ttindall | indexed | 2 | certificate | wait | 256 | 7,012,527 | -7,012,527 | 7,012,527 |
| ttindall | indexed | 2 | mean32 | retain | 32 | 1,621,016 | -1,621,016 | 1,621,016 |
| ttindall | build-index | 3 | certificate | wait | 256 | 7,318,604 | -7,318,604 | 223,508,479 |
| ttindall | build-index | 3 | mean32 | retain | 32 | 1,927,093 | -1,927,093 | 218,116,968 |
| ttindall | build-index | 2 | certificate | wait | 256 | 7,318,604 | -7,318,604 | 7,318,604 |
| ttindall | build-index | 2 | mean32 | retain | 32 | 1,927,093 | -1,927,093 | 1,927,093 |

| Archive / inventory | K | Always retain | Early conversion | Exact wait | Transferred threshold |
|---|---:|---:|---:|---:|---:|
| devvexus / full | 1 | 0 | -580,333,116 | +0 | +0 |
| devvexus / full | 3 | 0 | +378,380,712 | +0 | +378,380,712 |
| devvexus / full | 14 | 0 | +5,651,306,766 | +5,171,949,852 | +5,651,306,766 |
| devvexus / native | 1 | 0 | -580,333,116 | +0 | +0 |
| devvexus / native | 3 | 0 | +30,680,706,420 | +15,050,186,652 | +30,680,706,420 |
| devvexus / native | 14 | 0 | +202,616,423,868 | +186,985,904,100 | +202,616,423,868 |
| ttindall / full | 1 | 0 | -371,879,241 | +0 | +0 |
| ttindall / full | 2 | 0 | -77,844,683 | +0 | +0 |
| ttindall / full | 3 | 0 | +216,189,875 | +0 | +216,189,875 |

An existing index has 261,168 bytes. Building it from the physical seekable full stock took 130,589 bytes of length and signature reads, 32,641 seeks and a 261,168-byte write. The built-index pilot also reads the resulting directory. Its row reads access the complete packet body and prefix. With an unseekable stream, an additional full traversal to locate packets would consume more traffic than the maximum saving from early conversion compared with waiting.

The experiment fetched 16,210,852,884 disjoint native-response bytes and SHA-verified their order. The research prefetch comprised all 256 registered positions (127,141,888 raw bytes) and the common prefix, later reused when creating the full stock. The production pilot bill charges the rows actually consumed by each decision. File totals and byte counts are application-level. A SHA-256 reference reader physically scanned the entire full file fourteen times and the canonical file thirteen times. The scans provide I/O service evidence. The published fourteen web results establish the count of named quality evaluations, with no observed physical cold reads or buyer spending. [Pilot response receipts](raw-seal.json).

On one pinned low-priority logical CPU, creating and immediately checking the full packets took 2794.72 CPU seconds across the chunks. The first count-only and canonical-writer timers were lost after validation when receipt assembly failed. The surviving process observations give CPU ranges of 1,300–2,900 and 1,500–2,500 seconds respectively, including validation in the writer. Both physical restores were repeated. [Timer observations and bounds](recovery-timing.json). All charged serving sweeps have separately saved point timings. The JSON reports measured CPU and elapsed per pilot and per reference scan. The compressed-inventory JSON also sums the measured pilot, index work, first-pass action and needed subsequent scans as a CPU comparison. Separate cold conditions and CPU prices were unobserved. For the raw inventory, repeated native reads have exact logical sizes; the raw object was never retained or read fourteen times from disk. No repeated-raw-service CPU total is inferred. [Policy losses and all controls](policy-results.json).
