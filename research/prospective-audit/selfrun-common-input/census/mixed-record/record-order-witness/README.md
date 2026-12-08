# Two realized bitmap records with incomparable compatible-teacher sets

For Smol135, two same-size records of the **same teacher** each admit a physical alternative outside the closed convex hull admitted by the other record. Each alternative changes only the first position in census document 01. Both native and qeval writers were rerun on its two-position document. The protected 98,364-byte file was identical; the other eleven documents retain their original rows and authenticated files. Qwen05 yielded a mixed-preserving witness on its registered row. Every token omitted by both Qwen05 heads had native code zero, so the reverse construction had no eligible pair. [Registered search](PROTOCOL.md) · [Independent verification](verified.json)

| Family | File held fixed | Distinct proposals | Byte-identical with certified reversal | Pairs in strongest exchange | High-minus-low mass violation, row lower bound |
|---|---|---:|---:|---:|---:|
| Smol135 | Mixed | 76 | 54 | 3,048 | 0.00180975470 |
| Smol135 | Pure | 73 | 53 | 2,048 | 0.00069604435 |
| Qwen05 | Mixed | 75 | 53 | 512 | 0.00003991425 |
| Qwen05 | Pure | 0 | 0 | — | — |

The finite lists contained 84 proposals before deduplication in each nonempty direction. The 22, 20 and 22 failed distinct proposals changed the file required to stay fixed. The receipts keep every attempt, the two re-emitted file hashes and the coordinates of the strongest single and grouped exchanges. One-pair examples, with token IDs ordered from high to low in the original teacher, are (32965, 33745) and (11388, 25404) for the two Smol135 directions and (16928, 84862) for Qwen05. [Smol135 receipts](records/smol135.json.gz) · [Qwen05 receipts](records/qwen05.json.gz)

## Separation of each closed convex hull

Let $I,J$ be the high and low members of equally many disjoint pairs and let $s(p)=\sum_{i\in I}p_i-\sum_{j\in J}p_j$. With the mixed file held fixed the pure record retained both tokens of each pair, with strictly ordered binary32 log probabilities. The two ordered round-to-nearest subtractions used by the CPU log-softmax are nondecreasing in each logit for its common row maximum and common computed log-normalizer. Thus *every* teacher compatible with these pure bytes satisfies the coordinate ordering, and its closed convex hull satisfies $s(p)\ge0$. In the actual exchange each pair is omitted by the mixed head and shares a native code. The mixed document was re-emitted to test all remaining fields, including the headers, selected IDs and retained values. The exchanged teacher has negative $s(p)$. [Pinned log-softmax constraints](../../qeval-certificate/BOUNDS.md)

With the pure file held fixed all swapped coordinates were omitted by both heads. Each higher coordinate has a native code strictly above the lower coordinate and the outward native-weight lower endpoint for its code exceeds the upper endpoint for the other code. The positive weight normalization is shared. Every teacher with the original mixed bytes therefore satisfies the same order, and the inequality again passes to its closed convex hull. The unchanged pure file was re-emitted with its membership bits, indexed log probabilities and stored residual. Swapping the pairs reverses the sign of $s(p)$ exactly. Of the Smol135 coordinates omitted by both heads, 30,885, 4,670 and 2,844 had native codes 0, 1 and 2. The 118,699 such Qwen05 coordinates were all in code 0. [Native coordinate enclosures](../../../../native/max_condition/certificate.tex)

## Two normalized candidate files for each successful exchange

On the changed row give file $q_+$ logits $+1/4$ on $I$, $-1/4$ on $J$, and zero elsewhere. Set the logits of $q_-$ to their negatives. Both files have identical zero logits on all other rows. Since $|I|=|J|$, the two log partitions are equal. Both files are strictly positive after normalization and the maximum rowwise log-ratio oscillation is one. Their gap on the changed row is
\[
 D_{\rm KL}(p\Vert q_-)-D_{\rm KL}(p\Vert q_+)=s(p)/2.
\]

The ordered hull can return $q_+$ with zero worst regret. The other record admits the measured teacher and its protected-byte exchange. They have equal and opposite gaps. If $g$ is a lower bound on $s(p)/2$ in the original, every deterministic action has worst regret at least $g$ and every lottery has worst expected regret at least $g/2$ on that pair. The same sign functional, with coefficients $+1/2,-1/2,0$, lower-bounds the reverse teacher's distance in total variation from the ordered hull by $g$. Averaging over $n$ positions divides these lower bounds by $n$. These are certified lower bounds on the regret difference for these two files. The synthetic files impose no restriction on the original candidates or model architecture.

| Family and fixed file | Deterministic lower bound, row | Deterministic / lottery, two-position doc | Deterministic / lottery, 24-position panel |
|---|---:|---:|---:|
| Smol135 mixed | 0.000904877350 | 0.000452438675 / 0.000226219337 | 0.000037703222 / 0.000018851611 |
| Smol135 pure | 0.000348022179 | 0.000174011089 / 0.000087005544 | 0.000014500924 / 0.000007250462 |
| Qwen05 mixed | 0.000019957127 | 0.000009978563 / 0.000004989281 | 0.000000831546 / 0.000000415773 |

Both Smol135 deterministic bounds exceed 0.0001 nat on the two-position document. Each full-panel numerical lower bound is smaller than 0.0001. The positive full-panel values establish failure of a universal record order at this realized Smol135 input. Outcomes on the paper's 468 actual menus are a separate finite comparison. [Record-order theorem](../record-order.tex)

## Reproduction

The two writers are the pinned qeval top-K applied to Torch 2.6.0 CPU last-dimension log-softmax and the compiled scalar b13032 row writer. Torch reported AVX2 and one thread. The pure/mixed head counts are 10,753/4,608 for Smol135 and 33,237/14,244 for Qwen05. The two Qwen05 document files are each 303,932 bytes. The original doc01 files for each family were re-created byte for byte before the trials. The core numerical runs took 6.04 and 14.05 wall seconds (5.77 and 13.53 CPU seconds), excluding shared qeval initialization and compiler setup.

A second run in a fresh temporary directory reproduced all 224 distinct attempts, protected and unprotected hashes, numerical bounds and winner coordinates. The independent decimal check also reproduced the same receipt byte for byte. The protocol's local Git blob is `37b312917d42c8aab5a0bd1699276b3498e89142`, written at 06:09:37 UTC on 2026-12-08; the completed first-run family receipts were written at 06:12:03 and 06:12:17 UTC.

Run the following from the forward checkout, with the frozen bitmap inputs and teacher captures adjacent to it. Use a fresh output directory for a repeat search. The independent checker uses only the Python standard library and the original teacher and bitmap files. It decodes both layouts independently, checks all 24 document digests per family and all recorded byte-comparison outcomes, and verifies both the strongest single pair and the largest certified reversal in each successful direction. It swaps the recorded raw FP32 values, matches the resulting SHA-256, and bounds every exponential at 55 decimal digits with outward sums and divisions. The enclosed mass implies the stated bounds on the two normalized files.

```powershell
$study='research/prospective-audit/selfrun-common-input/census/mixed-record/record-order-witness'
$py='../qeval-env/Scripts/python.exe'
$run=Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
& $py -B "$study/run.py" ../selfrun-common-input --out $run
& $py -I -S "$study/verify.py" ../selfrun-common-input --records $run
& $py -I -S "$study/verify.py" ../selfrun-common-input --out "$study/verified.json"
```
