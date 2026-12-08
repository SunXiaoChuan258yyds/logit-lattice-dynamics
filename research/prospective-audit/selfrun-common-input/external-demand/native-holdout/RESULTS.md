# Held-out byte and reuse forecasts on public native teacher archives

The effective packet was smaller than the strongest registered complete lossless control on every held-out panel, by 16.6%–53.3%. Four pilot chunks did poorly at predicting the size of the next four. In the four eaddario model families, none of the effective-size, full-size or active-fraction predictions met the registered 10% relative-error target. In the two separate operator checks, the devvexus pilot predicted effective size and activity to within 2%, while the ttindall pilot missed both. Neither outside operator's full-size forecast met the target.

The original four-reuse test charged a read of the whole raw input and a write of the effective packet. Its forecast correctly favored keeping the full compressed packet in all four primary and both outside panels. Always keeping the full packet scored identically. When the converter instead read the available *compressed* input, the pilot got the sign right in two of four primary panels and one of two outside panels. The primary pilot missed both positive cases. These results distinguish actual per-read savings from the ability to forecast whether a conversion pays for itself on a new workload. [Original protocol](PROTOCOL.md) · [Compressed-input sensitivity registered during the pilot](COST-SENSITIVITY.md) · [Forecast committed before opening the holdout](forecast.json)

## Predictions and outcomes

Each table entry gives pilot prediction / observed holdout. A panel consists of four original chunks with two fixed, distinct rows each. The two outside operators remain separate from the four eaddario sources. Active fraction refers to the original scalar scorer's strict threshold. All size columns include the group directory, identities, source fingerprint, original target IDs, scale/minimum words, row tags and lengths. The full and effective packets use the same four-way row codec, which chooses the smallest of raw words, DEFLATE, shuffled-byte DEFLATE and bitmap/nonzero-value DEFLATE. The full version reconstructs every original word, including the padding lane where relevant.

| Archive | Active fraction (%) | Full lossless (bytes) | Effective (bytes) | Earliest positive reuse, raw input | Earliest positive reuse, compressed input |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B | 10.956 / 2.421 | 568,672 / 290,607 | 444,669 / 135,852 | 36 / 27 | 9 / 3 |
| Granite 4.1-8B | 1.373 / 6.955 | 42,859 / 190,433 | 30,379 / 131,427 | 132 / 30 | 6 / 6 |
| Gemma 4-26B | 8.533 / 0.997 | 504,558 / 79,950 | 360,120 / 66,712 | 32 / 322 | 6 / 12 |
| K2-Horizon-MoVA | 2.968 / 4.498 | 239,219 / 432,401 | 150,079 / 220,554 | 47 / 20 | 5 / 4 |
| ttindall Qwen4 | 3.385 / 2.687 | 326,572 / 251,397 | 183,488 / 151,554 | 30 / 42 | 4 / 5 |
| devvexus Qwen3.8 web | 2.169 / 2.207 | 209,388 / 239,517 | 124,205 / 126,274 | 49 / 37 | 4 / 4 |

The four primary effective-size errors were 227.3%, 76.9%, 439.8% and 32.0% relative to actual size. For devvexus and ttindall they were 1.6% and 21.1%, respectively. Even when all four held-out groups fit the pilot's minimum-to-maximum effective-size range, as with Gemma, its predicted mean was several times too large. The ranges were descriptive. No nominal prediction interval was registered.

## Which conversions pay?

Let \(F,E,A\) be the physically measured full, effective and raw framed panel sizes, and let \(R\) count subsequent reads. With raw input and an already available complete lossless control, the incremental saving is \(R(F-E)-A-E\). With compressed input it is \(R(F-E)-F-E\). If both packets must instead be produced from the raw source at the decision point, their common raw read cancels and the byte saving is \((R+1)(F-E)\). Thus the full archive's availability and the writer's input representation affect the actual action. Negative entries below are extra bytes moved by converting.

| Archive | Raw-input net at 4 reads, predicted / actual bytes | Compressed-input net at 4 reads, predicted / actual bytes | Per-read saving on holdout |
|---|---:|---:|---:|
| Qwen3.5-9B | −3,922,173 / −3,490,348 | −517,329 / +192,561 | 154,755 |
| Granite 4.1-8B | −1,586,487 / −1,501,431 | −23,318 / −85,836 | 59,006 |
| Gemma 4-26B | −3,977,068 / −4,208,460 | −286,926 / −93,710 | 13,238 |
| K2-Horizon-MoVA | −3,803,899 / −3,383,546 | −32,738 / +194,433 | 211,847 |
| ttindall Qwen4 | −3,584,668 / −3,725,698 | +62,276 / −3,579 | 99,843 |
| devvexus Qwen3.8 web | −3,756,989 / −3,646,818 | +7,139 / +87,181 | 113,243 |

All registered raw-input forecasts and actual nets at 1, 4 and 16 reads were negative. Four-read magnitude error on that estimand ranged from 3.0% to 12.4%; at sixteen reads the primary K2 magnitude error reached 225.0%. With compressed input, always deferring also scored two of four and one of two at four reads. These statements concern exact byte balances for these sampled rows. No purchaser's payments, realized future reuse, measured WAN throughput or downstream candidate inference enter the balance. The serving client is assumed to have access to the fixed corpus/context identified in the group header. This directory is not a complete stand-alone text corpus.

## Physical and scorer checks

The six immutable Hub objects contain 278,756,070,128 bytes combined. The registered range requests covered 43,598,712 bytes, including six 20-byte headers, 48 token blocks and 96 teacher rows. Every response used the exact returned HTTP 206 byte range and declared total length. The index supplied whole-object LFS hashes. We independently hashed every fetched segment and both physical packet types. The experiment did not rehash the entire remote archives. The ordinary and effective formats pay identical 76-byte panel directories and 64-byte group headers, before row payloads. The arithmetic replay checks both directory and per-row extents.

The pinned scalar CPU scorer ran on all 96 distinct positions, each with its original target and two deterministic FP32 probe candidates. For each of the 192 probe cases, all twelve returned machine fields agreed bitwise across the untouched original, the restored full packet, the restored effective packet, and the independently implemented ordered sparse oracle. This checks 2,304 case–field combinations, with the same target held fixed. No candidate model weights were fetched. The assessment does not replay a publisher's original inference, another engine's floating-point behavior or mean KL from all corpus rows. [Scorer implementation](../native-sufficiency/native_oracle.py) · [Row/range and score receipts for the pilot](pilot.json) · [Holdout receipts](holdout.json)

On the holdout panels a three-repeat local warm-cache benchmark measured complete compressed-input conversion at 0.204–0.705 s per eight rows. Reading and inflating the full packet took 0.012–0.025 s; the effective packet took 0.009–0.017 s. The measured writer reads the actual panel, canonicalizes its rows, computes the four-way compression, frames the output and writes it to the filesystem. Times exclude model execution, network transfer and durable-storage flush. All conversions reproduced the sealed panel hashes. These timings describe this build and host, without implying equivalent costs on other services. [Measured medians and all repeats](local-cost.json) · [Cost benchmark](cost.py)

## Reproduction

Run `python -I -S -B replay.py` for the standard-library-only result table. Use `--json` for the three reuse counts, errors, pilot-range coverage and both input-cost conventions. The replay recomputes the aggregates from row and group receipts. `run.py` with the registered Python environment provides `headers`, `pilot` and `holdout` stages; the last verifies the committed forecast before accessing its rows. `sources.py`, `inspect_external.py` and `roster.py` document discovery, inclusion and the fixed salt. Range URL and offset receipts permit reconstruction without fetching model weights. The retained raw files reside in `../native-holdout-raw` relative to the checkout root. The independent-operator files, missing AtomicChat reference, and other format exclusions are listed separately. [Source records](SOURCE-NOTES.md) · [Arithmetic replay](replay.py)
