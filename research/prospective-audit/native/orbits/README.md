# Constructing alternative teachers with identical prefix bytes

The published [protocol](PROTOCOL.md) fixes all 11 candidate pairs, both directions, and every width. This is an offline diagnostic of the information in the native observation. The held-out panels each have 24 documents and 96 rows. A witness is an alternative array of 96 finite binary32 logit rows. Distinct candidates, rivals, widths and directions can have different witnesses. The construction makes no assumption about which checkpoints could produce the alternative rows.

The online observation contains the paid bytes, their lengths and fixed public alignment. Hashes of paid bytes also agree. The auditor separately uses full-file and teacher hashes to establish provenance of the original capture. The impossibility statement requires that hashes of unbought data, a guaranteed identity of a deterministic hidden teacher, and free teacher recomputation are outside the reader's information. At full width a matching row also reproduces all native codes and both headers.

## Byte equality

The program checks the stored SHA-256 of the original teacher and every candidate NPY against the receipt or sealed prediction. It hashes the original R16A file, reproduces every original word and both header floats with the same writer that produced the panel, and checks the per-row digests. It also reads and authenticates each RBP1 prefix at its actual byte limit, decodes it, and compares both row headers and every visible code to R16A.

Within each row, sort original logits in increasing order, retaining stable token order on ties. Check that their codes are nondecreasing in this order. For each directed contrast, lexicographically sort token indices by visible high code and then by ascending or descending contrast. The exact contrast is the difference of two binary32 logits. If binary64 subtraction rounds, the error-free TwoSum residual breaks ties between equal binary64 differences. Assign sorted teacher logits to token indices in that order. Each group receives exactly its original multiset. Re-encode the proposed binary32 row. Compare the eight header bytes and the visible words byte for byte. Equal decoded high words encode to identical deterministic MSB-first planes, including byte-alignment padding. If either comparison fails, the original row remains the witness for that direction. Global file headers, metadata and token positions are the same. The second FP32 header passes the same byte comparison as the scale.

These two prospective packets were written by the pinned NumPy source-semantics producer, `native_intervals.encode_source_row`. Its source SHA-256 is `3414b7195d96403b9cbcf0aae84c06a01d4940ccad8b425a1a2f34dadc0b0a5d`. The replay used NumPy 2.2.6. A compiler or math library can accumulate the second header differently, so a packet from another producer requires the same re-encoding check against that producer.

## Score enclosure

For candidates A and B, the signed gap is the expectation of the exact logit contrast `d = b − a` under each attained teacher, plus `log Z_A − log Z_B`. The original teacher probabilities permute with its logits. Each measured teacher row has range below 511 nats, inside the retained range of `certified_softmax`. Its returned weights and relative error `r` therefore apply to every original token without a discarded exponential. The balanced binary64 dot product has at most 24 additions along a path. The implementation expands it by `(2r + 2^-44)(1 + max |d|)`. The candidate partition offsets and rounded subtraction error use the independently enclosed `contrast_with_partitions`. Residual additions and the final mean round outwards. The read-only verifier independently forms exact rational means from the 96 per-row binary64 endpoints and checks containment.

The upper endpoint of the minimized witness and the lower endpoint of the maximized witness give attained values on the two sides. A negative attained value and a positive attained value rule out a guaranteed strict sign. To refute a candidate's tolerance guarantee its own attained excess must strictly exceed gamma. For a download threshold, take the greatest attained lower bound over eligible rivals, and compare it with the previously sealed maximum-conditioned outer regret. The three reported statuses are guaranteed, impossible from these bytes, and open. Failing to refute an action leaves open compatible teacher multisets outside the permutation class. Unlike the online reader, this diagnostic is allowed to see the actual teacher.

## Results

Across 55 pair-by-width comparisons, all 110 extrema reproduced the disclosed bytes on all 96 positions, for 10,560 matching proposed rows and zero fallbacks. Every reported extremum is therefore attained on the observed row-permutation class. The following signed bounds give the upper endpoint of the minimum witness and the lower endpoint of the maximum witness, rounded inward for display (nat per position). The endpoints correspond to two separate teachers in a finite permutation class.

| Width | Smol layer26 minus layer08 | Qwen Rom minus static |
|---:|---:|---:|
| 4 | [−0.0023783305, +0.0024291897] | [−0.0369525703, +0.0337488563] |
| 6 | [−0.0003964915, +0.0003273666] | [−0.0050489430, +0.0059640826] |
| 8 | [−0.0001013538, +0.0000198081] | [−0.0006683713, +0.0012617097] |
| 12 | [−0.0000455785, −0.0000295336] | [+0.0000335927, +0.0005789514] |
| 16 | [−0.0000449322, −0.0000302827] | [+0.0000447090, +0.0005680648] |

At four bits both directions could exceed the tolerance for every Qwen pair. At six bits the sealed interval gave four strict orders, the witnesses reversed one and five remained open. At eight bits nine orders were certified and both signs were attained on the remaining pair, Rom/static. At twelve and sixteen bits Rom/static remained open. On Smol, strict sign reversal was attained at four, six and eight bits. At twelve and sixteen bits all allowed permutations kept the same sign, while the larger physical uncertainty set remained open. Both Smol candidates were ruled out as guaranteed actions at four and six bits. At eight bits layer08 was ruled out and layer26 remained open. At twelve bits layer26 was guaranteed and layer08 remained open. At sixteen bits both were guaranteed at tolerance.

Each Qwen table cell gives the counts of guaranteed, ruled-out and open actions, in that order. At three files the candidate that is open at six bits and guaranteed from eight is importance. At four and five files the candidate that reaches a guarantee is Artemis. For the two-file budget static is open at twelve and sixteen bits. The singleton requires zero measurement bytes.

| GGUF budget in bytes | Files | 4 bits | 6 bits | 8 bits | 12 bits | 16 bits |
|---:|---:|---:|---:|---:|---:|---:|
| 527,503,200 | 1 | 1/0/0 | 1/0/0 | 1/0/0 | 1/0/0 | 1/0/0 |
| 527,503,680 | 2 | 0/2/0 | 0/2/0 | 0/2/0 | 0/1/1 | 0/1/1 |
| 527,503,936 | 3 | 0/3/0 | 0/2/1 | 1/2/0 | 1/2/0 | 1/2/0 |
| 532,402,496 | 4 | 0/4/0 | 1/3/0 | 1/3/0 | 1/3/0 | 1/3/0 |
| 532,517,120 | 5 | 0/5/0 | 0/4/1 | 1/4/0 | 1/4/0 | 1/4/0 |

At the four-file budget a four-bit-compatible teacher makes Artemis worse than importance by at least 0.01385635 nat. At six bits the sealed maximum-conditioned upper gap is negative for every eligible rival. Thus the first sufficient depth for Artemis on this menu is exactly six bits. At the five-file budget six bits leave Artemis open, so the corresponding inference is weaker.

## Commands

From the checkout root, with the external capture directories in their original locations, run

```powershell
$method = 'research/prospective-audit/native/orbits'
python -B "$method/replay.py" --market smol-pair --work ../smol-pair
python -B "$method/replay.py" --market qwen-stress --work ../qwen-stress
python -B "$method/verify.py"
```

The two summary JSONs in `evidence` contain the original input hashes, prefix hashes, each attained and proposed panel SHA-256, numbers of matched headers, code rows and fully matched row bytes, directed score endpoints, the sealed outer intervals and all deployment budgets. Panel hashes use row-major little-endian FP32 bytes without an NPY wrapper. Each gzip JSONL records direction, width, row, equality flags, proposed row SHA-256 and hexadecimal score endpoints. A rejected proposed row selects the corresponding original row. The compact report also records hashes of the 96 original rows and a second digest of the 96 ordered row hashes per proposed and attained panel. The default verifier independently recomputes these ordered commitments, checks the interval means with exact rational arithmetic and looks up the sealed outer intervals. It reads only repository files. To regenerate witness logits into temporary directories and compare every resulting hash, run

```powershell
python -B "$method/verify.py" --work-root ..
```
