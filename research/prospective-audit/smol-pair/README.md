# Choosing the first Q8_0 block in SmolLM2-135M

The two equal-size candidates each replace seven BF16 matrices in a single block of the same working GGUF. The last 24 articles of the external Simple English Wikipedia manifest provide 96 evaluation positions. The public input lock is commit `cd711d798ccea466e921ac02cb80a1a3f876730b`. [Protocol](PROTOCOL.md) · [Model identities and article hashes](manifest.json)

Layer26 had mean forward KL 0.00009318572 nat/token and layer08 had 0.00013068703. Their signed gap was −0.00003750131, inside the registered tolerance of ±0.0001. Layer26 had smaller KL on 16 of the 24 articles. The numerical predictions were pushed at commit `e3da7453003b998be63a1331dd12b1edb7543855` before the dense scores were opened. [Packet predictions](predictions.json) · [Paired dense outcomes](results.json)

| Bits | All-row bytes | Coordinate-box interval | Maximum-conditioned interval | Whole articles | Whole-article bytes | Whole-article interval |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2,360,108 | [−6,737.17, 6,501.04] | [−5,242.94, 5,249.34] | 6 | 2,359,532 | [−101,397.53, 96,454.99] |
| 6 | 3,539,756 | [−1,635.31, 1,501.88] | [−1,308.80, 1,166.08] | 9 | 3,539,276 | [−86,462.61, 78,977.16] |
| 8 | 4,719,404 | [−460.72, 375.32] | [−373.90, 288.98] | 12 | 4,719,020 | [−71,902.76, 61,749.91] |
| 12 | 7,078,700 | [−107.36, 27.36] | [−101.42, 21.82] | 18 | 7,078,508 | [−35,467.31, 30,421.64] |
| 16 | 9,437,996 | [−85.41, 5.77] | [−85.04, 5.41] | 24 | 9,437,996 | [−85.41, 5.77] |

Intervals in the table are layer26 minus layer08 in millionths of a nat/token, rounded for display. Both all-row readers first guaranteed layer26 at 12 bits, 4,718,592 additional bytes after the four-bit prefix. At 16 bits both candidates met the tolerance. The matched whole-article reader first guaranteed both at 16 bits. All 15 intervals include zero. The four point readers selected layer26. The uniform and grouped readers shared a 589,824-byte top-512 packet, whose certified signed interval was [−0.001558033, 0.001552795]. The portable mlx-kld top-512 reader used 294,912 bytes and CPU qeval top-128 used 147,840 bytes.

The teacher and both candidates each ran on 24 articles, giving 72 native forward calls. Each output array stores 96 rows of 49,152 binary32 logits in 18,874,496 bytes including its NumPy header. Each candidate GGUF occupies 267,567,680 bytes and saves 3,317,760 bytes against the BF16 teacher. The table counts teacher-packet bytes read per method. Candidate logits, shared metadata and original inference costs are separate.

## Reproduction

From this directory, `python -B verify.py` checks the archived signed gaps, action decisions, byte accounting and predictions with the Python standard library. Providing `--work PATH` additionally recomputes the per-document dense scores and maximum-conditioned intervals from the saved candidate outputs, teacher outputs and packet bytes. [Read-only verifier](verify.py)

To reproduce native inference in a fresh checkout on x64 Windows, supply the pinned GGUF, b13032 DLL and quantizer directory, SimpleWiki Parquet, Python environment with CPU qeval dependencies and source file identified in the prospective audit. The runner accepts those paths through `--teacher`, `--dll`, `--corpus`, `--qeval-python` and `--qeval-source`, with `--work` for local intermediate files. Run `python -B run.py` with stages `prepare`, `capture`, `packets` and `reveal` in that order. For the original prospective experiment, the input and numerical prediction locks were separate public commits. [Runner](run.py) · [Historical GGUF recipe](../../../docs/LAYER_NATIVE_SOURCE.md) · [Source corpus](../transfer/README.md)
