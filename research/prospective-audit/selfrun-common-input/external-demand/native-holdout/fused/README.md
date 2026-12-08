# Creating the replacement during a read that must happen anyway

The previously registered retrofit compares retaining a complete compressed reference with running a separate conversion job. An evaluator can also create the replacement while serving its first candidate batch. This comparison was added after the original holdout and demand results were known.

Let $F$ and $E$ be the original and effective sizes in bytes. Suppose there are $K \ge 1$ separate cold scans in total. Retention reads $KF$. The first request in the fused implementation reads $F$, serves its original rows, and writes $E$. The remaining $K-1$ requests read $E$ apiece. The saving is therefore $K(F-E)-F$. A separate conversion job reads $F$, writes $E$, and still serves all $K$ requests by reading $E$ each time. Combining conversion and serving saves exactly one effective read. If all clients share one scan, writing the replacement adds $E$ bytes and saves no subsequent reads.

For each of the six held-out reference panels, the converter consumed the complete compressed packet once, handed the eight unchanged native rows to the first reader, and wrote the effective packet. SHA-256 checks matched the original rows served by an independent read-only pass and the target file produced by the previously frozen offline converter. Verification reads are excluded from both cost models. The implementation buffers one eight-position panel at a time. This is measured byte traffic for the defined workload. Compute, filesystem cache, partial writes, private demand and historical billing require separate measurements.

| Public reference | Candidates with results | Separate conversion saving (bytes) | Fused conversion saving (bytes) | First positive scan, pilot / observed |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 12 | +1,430,601 | +1,566,453 | 5 / 2 |
| Granite 4.1-8B | 8 | +150,188 | +281,615 | 4 / 4 |
| Gemma 4-26B | 7 | −53,996 | +12,716 | 4 / 7 |
| K2-Horizon-MoVA | 8 | +1,041,821 | +1,262,375 | 3 / 3 |
| ttindall Qwen4 | 2 | −203,265 | −51,711 | 3 / 3 |
| devvexus web | 14 | +1,219,611 | +1,345,885 | 3 / 3 |

Gemma changes from a loss to a small gain. Under one cold scan per published candidate, all six fused decisions can be recovered just by applying the three-scan threshold from the separate 4B archive, without sampling the new source. The six target pilots also get all six. Always converting gets five and always keeping gets one. Each retrospective decision concerns only eight positions. With only one shared scan, retaining the old packet wins all six. These conditional outcomes are distinct from the registered, less accurate forecasts of the payback point itself.

[Per-row input hashes and physical output digests](measurements.json) · [Original costs, menu provenance and raw-input control](../DEMAND.md)

From the repository root, run `python -B research/prospective-audit/selfrun-common-input/external-demand/native-holdout/fused/fused.py` after reconstructing the six holdout packets with the parent study. Only the small hash and byte ledger is needed to check the arithmetic.