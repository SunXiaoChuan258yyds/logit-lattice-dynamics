# C++ writer replay of the observed eight- and sixteen-bit witnesses

The b13032 source-compiled writer reproduced the observed packets and accepted all **768** proposed rows. Each row is a permutation of the observed teacher's FP32 logits. Each direction for a pair and width uses all 96 rows to define one alternative teacher. Candidate logits and document weights are fixed.

| Signed KL difference | Paid bits | Lower witness, nat/position | Upper witness, nat/position | Consequence of the two witnesses |
| --- | ---: | ---: | ---: | --- |
| Qwen Rom minus Static | 8 | −0.00066837136 | +0.00126170979 | Each action can exceed the tolerance under the same bytes. |
| Qwen Rom minus Static | 16 | +0.00004470896 | +0.00056806484 | Rom is within tolerance in one witness and exceeds it in the other. |
| Smol layer26 minus layer08 | 8 | −0.00010135389 | +0.00001980812 | Either file can win. Layer08 exceeds the tolerance in the first witness. |
| Smol layer26 minus layer08 | 16 | −0.00004493229 | −0.00003028260 | Both observed witnesses place layer26 first with a gap below tolerance. |

The table gives the two constructed teachers' scores, with full outward enclosures in [the receipt](evidence/upstream-cpp.json). Other completions may attain different values. The tolerance is 0.0001 nat/position.

The program extracts the unchanged `nearest_int` and `log_softmax` functions from the source file with SHA-256 `393eebf0974352aa5906aaef5051d1350090492b9102c60c1ce75b1aec65bd24`. It compiles them for Windows x64 with Zig/Clang 0.13.0 and binds `expf` and `log` to the local Windows UCRT. The native row writer returns the two binary32 header fields and one unsigned 16-bit code per vocabulary coordinate. The code compares the literal bits of both header fields and all paid high code bits. All 384 original row/width observations matched the earlier NumPy packet. At the tested widths, all 768 transformed C++ rows matched both the earlier encoding of the same proposed teacher and the C++ writer's original paid bytes. The test ran the upstream C++ arithmetic on previously captured logits.

The replay separately tests equality against the source-compiled writer's own original packet and against the released Python packet. A failed permutation reverts to the original teacher only when that teacher encodes to the target bytes. This dataset required zero reversions. The receipt records the per-field mismatch counts, the source, compiler and UCRT digests, the ordered proposal hashes, and both scores after any reversions.

Run from the repository root with local copies of the pinned perplexity.cpp, Zig executable and both captured panels.

~~~text
python -B research/prospective-audit/native/orbits/check_cpp_writer.py --source PATH_TO_PERPLEXITY_CPP --zig PATH_TO_ZIG --qwen-work QWEN_STRESS_DIR --smol-work SMOL_PAIR_DIR --output OUT/upstream-cpp.json
~~~

After placing the compact receipt alongside both published orbit summaries and their row files, compare the ordered proposal hashes and the outward intervals using only the small evidence files.

~~~text
python -B research/prospective-audit/native/orbits/check_cpp_writer.py --check-receipt research/prospective-audit/native/orbits/evidence/upstream-cpp.json
~~~
