# Reinvesting the bytes of a losslessly compressed pure bitmap

On the LFM RFC panel, an original 131,132-byte pure bitmap cannot distinguish two teacher arrays that change the selected real quantization. At the **same 131,132 bytes per document**, either of two reversible records certifies all eight previously unresolved menus. One subdivides the omitted tokens by probability and local mass. The other simply retains more high-probability entries. Both reconstruct each original bitmap exactly and preserve every existing pure decision. The latter is the strongest coverage control in this study. Every tested coverage gain of the grouped record was also obtained by the extended head.

The physical formats and evaluation rule were committed before generating either refinement. Candidate arrays and original decisions had been examined in earlier research. This is a registered engineering experiment on development assets. The later public QuantDiff records contain aggregate divergence summaries rather than the teacher and candidate vocabulary arrays required by these formats. [Protocol](PROTOCOL.md) · [Original LFM physical witnesses](../heldout-layout/real-menu-witness/README.md)

## What is stored

For the supported even vocabulary $V$, each original BMPS row holds a binary32 residual, $\lceil V/8\rceil$ support bytes and $K$ binary32 log probabilities in increasing token ID. The new envelope retains all 40 non-magic document-header bytes. It uses the already charged four-byte magic to distinguish a raw document from one of the three new layouts. Each compressed row begins with a four-byte stream length. The stream is raw DEFLATE at level 9 over the residual, support bytes, and the four byte planes of the original floating-point words. The supplemental payload and zero padding follow within the original row extent. If any row cannot accommodate its required fields, the original BMPS document is the complete output. The first bytes unambiguously distinguish this fallback. Byte shuffling and DEFLATE are established compression techniques. [HDF5 shuffle filter](https://support.hdfgroup.org/documentation/hdf5/latest/group___d_c_p_l.html) · [RFC 1951](https://www.rfc-editor.org/rfc/rfc1951)

All extensions store a binary64 outward interval for the largest true normalized probability. The norm-only control pads the remaining space. The extended head selects high-valued omitted entries using the certified softmax central values, with stable token-ID tie breaking. It compresses a bitmap over the remaining alphabet and the byte-shuffled binary32 normalized values. It charges the extra count, stream length and outward upper cutoff for the rest. The doubling/bisection search retains the largest tested fitting head, with no claim that compressed size is monotone. The grouped record stores outward binary32 endpoints for the sum of omitted probabilities in each run of 256 consecutive vocabulary IDs. A signed binary exponent scales a linear quantizer for the omitted probabilities. The remaining bytes carry successive bit planes in omitted-token ID order, including a partial final plane. No candidate or requested contrast is used to encode any field.

Let $P(z)$ be the original physical file and $R(z)$ any of the new files written from that teacher. An explicit decoder $D$ satisfies $D(R(z))=P(z)$. Thus
\[
 \{z':R(z')=R(z)\}\ \subseteq\ \{z':P(z')=P(z)\}.
\]
Composing an old reader with $D$ reproduces its complete input and its decisions, including ties or randomization with the same seed. The new service first runs that reader and consults additional information only after abstention. A strict improvement for some file does not imply that every file compresses or that all future menus gain. The supplementary guarantee presupposes that the input bitmap and writer-side logits belong to the same teacher and aligned rows.

## Certificate and numerical contract

For each row, the original ordered-logit boxes enclose probabilities relative to the true peak. Multiply by the stored peak-probability endpoints, rounding outward. For the head extension intersect with the extra word intervals and remaining cutoff. For the grouped extension intersect with the successive probability bins and impose each group-mass interval. The retained head may be treated as one additional group, with mass bounded by one minus the sum of the tail-group endpoints. The original AVX2 or offset certificate is always preserved separately.

More explicitly, suppose $\ell_i\le p_i\le u_i$ and $L_j\le\sum_{i\in G_j}p_i\le U_j$ for a partition. For any finite multipliers $\mu_j$ and signed candidate contrast $d$,
\[
 \sum_i p_i d_i\le
 \sum_j\max(\mu_jL_j,\mu_jU_j)
 +\sum_j\sum_{i\in G_j}
 \max\{(d_i-\mu_j)\ell_i,(d_i-\mu_j)u_i\}.
\]
Apply this also to $-d$. The reader chooses each multiplier using the ordered contrast and available capacities. Only the displayed dual residual is used for validity. A nonoptimal multiplier weakens the certificate. Add the original outward candidate log-normalizer difference, average the row intervals outward, and intersect with the archived pure pair bounds. The tolerance is exactly $10^{-4}$ nat per position.

The writer uses the existing FP32-input certified softmax, which returns a central value and a relative error allowance and truncates contributions beyond 512 nats. The implementation requires the returned allowance to be at most $2^{-36}$, widens individual quantization bins by relative $2^{-34}$ and absolute $2^{-690}$, and includes up to 256 negligible terms when enclosing group masses. At most 255 additions form each group sum, whose binary64 rounding error is covered by the same relative enlargement. The head extension allows relative $2^{-22}$ and absolute $2^{-147}$ for binary32 rounding including subnormals. The reader evaluates the dual residual with pairwise binary64 summation. With $V\le2^{24}$, its at most 24 summation stages and the product, subtraction and final addition errors are covered by
\[
 2^{-34}\max(1,\|d\|_\infty)\bigl(1+\sum_i u_i+\sum_j U_j\bigr).
\]
This follows since $|\mu_j|\le\|d\|_\infty$, so the absolute magnitude of the residual summands is bounded by $\|d\|_\infty(2\sum_i u_i+\sum_j U_j)$, and the binary64 unit roundoff is $2^{-53}$. Nonfinite teacher rows take the raw path. The existing softmax and original physical sparse-reader assumptions remain part of the certificate. [Softmax enclosure](../../../../experiments/market_score.py) · [Encoder](codec.py) · [Supplemental bounds](reversible_bounds.py)

## Development results

All entries count certified actions at the registered tolerance on the recorded menus. QA used archived first-position logits and newly reconstructed same-budget BMPS/BMIX counterparts to its historically published indexed formats. Panels and their document subsets overlap.

| Scope | Menus | Pure | Mixed | Two-field mixed | Norm only | More head | Grouped tail |
|---|---:|---:|---:|---:|---:|---:|---:|
| Designed Smol/Qwen census | 468 | 462 | 462 | 462 | 466 | 468 | 468 |
| Held-out projection recipes, two teachers | 336 | 328 | 330 | 336 | 328 | 336 | 336 |
| Gemma publisher triples | 70 | 70 | 70 | 70 | 70 | 70 | 70 |
| Gemma matched-size pair, two panels | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| Pythia/Smol publisher pairs, per document | 96 | 95 | 96 | 96 | 96 | 96 | 96 |
| Natural books, full panels / single documents | 4 / 48 | 4 / 48 | 4 / 48 | 4 / 48 | 4 / 48 | 4 / 48 | 4 / 48 |
| QA, full panels / single questions | 2 / 96 | 2 / 94 | 2 / 95 | 2 / 95 | 2 / 95 | 2 / 96 | 2 / 96 |

The original published service used the strengthened mixed reader on Gemma and Pythia/Smol, represented in both mixed columns for those panels. Its point reader and task accuracy are separate outcomes. There were no new independent publisher releases in this experiment.

Across 228 documents and 360 rows, each format occupied 31,427,184 bytes, including padding. All 1,080 row reconstructions (three methods) gave the original document bytes. Every observed row compressed. A deterministic small-row fixture exercised the unchanged raw path. After the blind read, replay checked 94,242,816 reconstructed coordinate enclosures against the dense central probabilities, 1,464 newly evaluated method–row–pair intervals against independent dense outward reference intervals, and 3,355 certified actions, including inherited decisions. Every checked action met the tolerance. These counts include repeated scopes, formats and candidate files.

For the 12 LFM RFC positions, the six original documents used 786,792 bytes. Their 12 length-prefixed streams contained 572,719 compressed **payload** bytes in aggregate, with additional length and document-header fields charged. The original head contains 14,337 of 65,536 tokens. The extended head adds 4,259–4,842 entries per position. The grouped record buys two full binary planes for each of the remaining 51,199 tokens and one extra bit for the first 21,408–29,672 omitted-token IDs. For each of the two published alternative teachers, the original PyTorch writer reproduced all six original pure files byte for byte; all six grouped records and all six extended-head records changed. The norm-only files also changed, yet the norm-only certificate still abstained on all eight menus.

On the observed LFM teacher the grouped bound on mean loss of $\mathtt{ddd}$ minus $\mathtt{dug}$ was below $-0.0031626$ nat; for $\mathtt{ugd}$ minus $\mathtt{udg}$ it was below $-0.0043787$. The extended-head upper bounds were below $-0.0011899$ and $-0.0024831$, respectively. Every third competitor in each full menu was checked. Seven affected menus share the first pair. Across the two original compatible worlds the established lottery-regret lower bounds for the old pure reader were 0.0015485 and 0.0006757 nat, both above tolerance. The paired evidence proves strict information refinement for these real files under the stated numerical contracts. The strongest simpler control also certifies every one of these winners. [Existing impossibility proof](../heldout-layout/real-menu-witness/main.tex) · [Physical re-emission](witness.py)

## Measured cost

Across the complete development records, writing the norm-only, extended-head and grouped extensions took 8.96, 69.79 and 9.53 seconds respectively in the observed run. These are incremental writer computations starting with the existing BMPS and resident teacher rows; building the original BMPS and running a teacher are separate acquisition costs. The extra-head search recompresses trial prefixes, accounting for much of its cost.

A second benchmark ran each stored format on the same resident candidate rows and computed the full original pure certificate before any extra score. Each figure is the median of three rotated-order executions. File reading, decompression, baseline scoring and any supplemental scoring are included. The shared candidate log partitions were computed once per request before timing. The LFM request used 0.39 seconds for these and the Gemma request used 2.85 seconds. Candidate forward passes and teacher fallback after an abstention were not measured anew.

| Real three-file request | Pure | Norm only | More head | Grouped tail |
|---|---:|---:|---:|---:|
| LFM RFC, ddd/dgu/dug | 0.74 s, abstain | 1.67 s, abstain | 1.91 s, release | 2.74 s, release |
| Gemma earlier panel, IQ4_NL/IQ4_XS/Q3_K_M | 3.65 s, release | 3.84 s, release | 4.01 s, release | 3.80 s, release |

For LFM the grouped computation costs roughly two extra seconds over pure before pricing an avoided fallback. The head extension costs roughly 1.17 seconds extra. On Gemma all readers released immediately after the original test; there was run-to-run variation. These are component timings from one host, not a measured customer-facing speedup.

## Reproduction

With only the standard library, run `python -B replay.py` to obtain the table, physical and numerical verification counts and request timings from `evidence.json.gz`. The archive includes per-document SHA-256 receipts and costs, every attempted correction on an original abstention, row bounds, the two alternative-teacher hash comparisons and individual timing repeats. For a heavyweight replay, use the existing CPU Python environment that the parent study used and its authenticated local assets under the repository's parent. Set `$qpy` to that environment's executable. From this directory:

~~~powershell
& $qpy -B qa_basis.py
& $qpy -B writer.py lfm350 smol360 census-smol135 census-qwen05 gemma270 pythia smol panel1-smol135 panel1-qwen05 panel2-smol135 panel2-qwen05 qa-lfm350 qa-smol360
& $qpy -B evaluate.py lfm350 smol360 census-smol135 census-qwen05 gemma270 pythia smol panel1-smol135 panel1-qwen05 panel2-smol135 panel2-qwen05 qa-lfm350 qa-smol360
& $qpy -B verify.py
& $qpy -B witness.py
& $qpy -B timing.py
& $qpy -B replay.py --collect fresh-evidence.json.gz
~~~

The heavyweight runner uses only the original local captures and fresh outputs in `../reversible-bitmap-raw` relative to the repository root. The blind evaluator blocks access to the teacher arrays and dense reveal. New timings belong to the new run; packet hashes, menu actions and numerical enclosures are checked separately. The cache-time external evaluation frame supplies no compatible unrevealed full logits, so a prospective release claim remains untested.
