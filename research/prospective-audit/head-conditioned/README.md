# Conditioning native prefixes on the released SmolLM2-135M output matrix

Four new contexts were selected before inference from the registered LAMBADA and WikiText parquet revisions. Each row supplies three binary comparisons among actual Q4_K_M publisher files. At an excess threshold of 0.0001 nat, all 12 underlying dense comparisons had a material gap. The registered primary prediction of an additional four-bit certificate failed.

| Per-precision counts out of 12 | 4 bits | 6 bits | 8 bits |
|---|---:|---:|---:|
| Independent native weight bins, registered fractional reader | 0 | 6 | 10 |
| Native peak plus both header fields, post-lock comparison | 0 | 8 | 10 |
| Known output matrix plus a four-byte verified row residual | 0 | 7 | 10 |
| Intersection of the two preceding readers | 0 | 6 | 10 |
| Union of the two preceding readers | 0 | 9 | 10 |

At six bits, adding the output-matrix certificate to the strongest implemented native reader covers one additional pair. That native reader covers two pairs the matrix reader alone misses. On LAMBADA source row 1632, the bartowski-minus-QuantFactory dense forward-KL difference is enclosed in [−0.016602674, −0.016602673]. The original native fractional interval extends to +0.002570. The peak-and-normalizer version extends to +0.000960. The paid matrix bound is at most −0.001556. A second program proves an upper bound of −0.001528 using integer matrix products, an independently verified inverse residual, and 80-digit decimal exponential and logarithm calculations. The extreme independent-bin examples can have either sign; physical stock realizability of those two examples is unknown. [Full per-comparison outcomes](outcomes.json) · [Peak-and-normalizer outcomes](both-headers.json) · [Independent scalar certificate](six-bit-independent.json)

## Observation and release order

The protocol commit is 097a6ade97284006d2866f6aa43da518b2b8a183. Document IDs and per-document text, context and target hashes were locked at 8348d8dafdd1dfadfb479187ba5b002788dbf0a5. LAMBADA indices are 1632 and 1790. WikiText paragraph indices are 2567 and 4124, article-title indices 2565 and 4122. Each teacher-only writer used the fixed 49,152 by 576 tied F16 head, 56,623,104 bytes, to check the maximum full-row error of a candidate-independent fit up to a common shift. Four binary32 bytes disclose the error; neither hidden coefficients nor a candidate preference is supplied. The counts quantify over all real coefficients, offsets and their bounded residuals. The original stock observation has no such side field. [Protocol](PROTOCOL.md) · [Document lock](document-lock.json) · [Proof](THEORY.md)

The twelve stock/paid packets were fixed first. Then the three candidate files were evaluated on the four contexts. Exact file, document and row hashes are bound in the two producer manifests. The reader accesses matrix bytes, purchased packets, candidate logits and public IDs. It never opens the dense teacher NPY. The teacher-only writer saw its original logits; its numerical radius does not bound floating-point error for previously unseen hidden states. Predictions and reader bytes were published at 3f11073f61f1dd866b54902da4593f1d3fc828f3 before the outcome verifier opened the original teacher. The stronger peak-and-header comparison, exact fixed-point recheck and physical search were performed after that prediction lock. [Teacher packet receipts](teacher-packets.json) · [Candidate receipts](candidate-rows.json) · [Locked predictions](predictions.json)

## Search and computational scope

The search covered four seeds, two directions, three menus, three precisions, four documents and 32 steps, for 9,216 actual invocations of the released Alder Lake CPU GGML terminal multiply and pinned C++ cache writer. It started from prefix-only fits and compared the original eight-byte header and every high code. There were zero complete matches and zero header matches. The closest high-code vector differed in 425 positions. The measured wall time was 144.08 s. This unsuccessful finite search proves no universal exclusion. The 120 earlier native-cache collisions used freely varied binary32 logit arrays; those constructions did not establish a shared physical output matrix. A matching terminal operand, if found, would still need independent evidence to establish reachability by natural text. [Physical search ledger](physical-search.json) · [Earlier collision construction](../native/orbits/README.md)

Sixteen original FP32 NPY files and twelve physical paid packets total 3,590,288 bytes under data/. The exact teacher/candidate GGUFs, both original parquets, b13032 CPU runtime and original writer are taken from the registered publisher-transfer and native-cache work directories. The full-vocabulary coefficients are stored in the published GGUF. Only this directory and the prior large inputs are needed. No new dense full-model forwards are needed to verify. The isolated replay recorded 2.82 s for model identities and document selection, 3.01 s for writer compilation and complete packet rebuilding, 69.97 s for the paid reader, and 1.70 s for independent-bin and dense comparisons. The original 16 full-forward times were not separately instrumented. [Replay receipt](replay-receipt.json)

## Reproduction

Use the enclosing Windows CPU release environment with NumPy 2.2.6, PyArrow, pinned Zig 0.13.0 and the recorded UCRT. Place this directory under its original project path, with the prior published raw-work layout. The following commands run from this directory. The complete verify command reconstructs all twelve stock and augmented packets, replays all 36 frozen numerical predictions byte for byte, checks dense intervals against the archived outputs, reruns the strongest native baseline, and redoes the independent fixed-point certificate. Adding the flag also repeats the 9,216 physically executed search trials and checks every recorded result except wall time. Neither command opens a new model context.

~~~powershell
python -B -X utf8 verify.py
python -B -X utf8 verify.py --repeat-search
~~~

The single six-bit checked exclusion can be reproduced on its own without opening the original dense teacher once.

~~~powershell
python -B -X utf8 independent_certificate.py --verify
~~~

The separate entry points are select_documents.py, capture.py, reader.py, reveal.py and both_headers.py. Proposal routines may use ordinary floating point. The independent checker reads the frozen dyadic multipliers, verifies an anchor inverse by exact integer matrix arithmetic and computes the exact residual of the dual on all public weight rows. The first attempt with a zero-centered hidden enclosure gave a valid bound too loose to establish the sign. Centering the same inverse bound at a dyadic prefix-only guess closed it. Different BLAS settings may produce different admissible multipliers; the verifier uses the 164,392-byte frozen witness, SHA-256 cb89834bf396d9e756ae9c0574c2dce2c1d92cec1ee0d20caa72bd3eab6f6b6f. The decimal check reproduces the certified gap without optimizing new coefficients. [Independent checker](independent_certificate.py) · [Fixed-point witness](six-bit-dual.i64)
