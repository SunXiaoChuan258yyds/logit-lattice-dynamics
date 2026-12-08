# Halocline quality-gate replay on Qwen3.5-4B

On five measured positions, restoring the effective native archive gave the same ten TSV fields as the original Qwen teacher. Restoring the lossless archive also gave the same rows. The effective reconstruction changed from 21 to 41,698 teacher bytes per tested row. Four positions were selected before the original Qwen experiment. The fifth was the earliest position in the frozen candidate scores where the model and teacher preferred different tokens. The complete source block contains 383 positions. The other 378 were outside this Halocline replay. [Measured rows and input hashes](receipt.json)

| Selection | Position | Candidate top | Teacher top | Absolute log-probability difference at teacher top |
|---|---:|---:|---:|---:|
| Registered | 659 | 2,201 | 2,201 | 0.008711 |
| Registered | 678 | 283 | 283 | 0.012495 |
| Registered | 749 | 4,530 | 4,530 | 0.292191 |
| Registered | 751 | 39,647 | 39,647 | 0.181700 |
| Earliest disagreement | 386 | 1,801 | 8,379 | 0.401657 |

The recording uses a real Qwen3.5-4B-Q4_K candidate forward on WikiText, original chunk 147 at context 768 and vocabulary 248,320. Each row was read directly from the existing FP32 candidate array. The prior full-array digest was `14751da394eafe062aae3444c82ab0adbde52dd7e87bb0a9dd2aa3741dffc2f7`; this run hashed the individual tested rows. The source teacher was read from its registered upstream byte ranges. Both physical `.nka` files were hashed in full before decoding the selected rows. They contain a standalone one-chunk extract, whose native chunk number is 0. The receipt includes the original-archive chunk-147 lines as well. After reindexing, all ten fields agree. The two original chunk identifiers account for the only text difference before reindexing. [Original forward receipt](../../../cross-evaluator/forwards/target.json) · [Prior single-chunk archive validation](../../../native-archive/public-v11.json)

## Scorer and numerical meaning

The three publisher revisions listed in the receipt contain byte-identical `ppl_gate.hpp` and `bench_main.cpp`. The driver copies the entire `PplGate::row` method from the checked header into a single-thread Windows CPU harness without changing its text. The original method calculates the native row offset, reads its input, scores, selects token IDs, and emits its own ten-column format string. The host adapter supplies bounds-checked row access against the expected offset, typed views, the Windows UCRT math functions and the UCRT output formatter. It records the six integer fields and four unrounded floating fields as well as the printed output. These were compared across the original one-chunk layout and each reconstruction. The source method SHA-256 is `9ff25927576372f0f8d58298f50b800b80c47bfbbcf637f62471a08201760046`. This exercises the publisher's row-scoring code in a local harness. The publisher's GPU engine, request scheduling and 35B model were outside this run. [Upstream quality gate](https://github.com/T-Crypt/halocline/blob/0fc23975b3da6b066dcd43460bf5f8228827ed1b/include/halo/program/ppl_gate.hpp#L137-L172) · [Upstream benchmark entry](https://github.com/T-Crypt/halocline/blob/0fc23975b3da6b066dcd43460bf5f8228827ed1b/src/program/bench_main.cpp#L1168-L1172)

The scorer chooses each first maximizing vocabulary ID using strict comparisons. Let `top_base` be the first maximum of the decoded teacher log probabilities and `lse` be the candidate's native log normalizer. The distinctive tenth field takes the absolute value after subtracting the teacher maximum from the binary32 difference `logit[top_base] - lse` in binary64. It is therefore sensitive to the candidate score at token 8,379 even when the candidate itself prefers token 1,801. The compact receipt stores the three operands per position. The KLD sum uses only teacher entries with decoded log probability strictly above −16. Existing native KLD, NLL, base NLL and top agreement matched the frozen scores on every tested position. A separate computation using binary64 exponentials and a compensated partition sum reproduced the rounded tenth field for all five, including the unprinted precision.

## Reproduction

From this directory, run the compact check with Python 3.10+ and the standard library.

```text
python -I -S -B -X utf8 verify.py
```

For the physical Windows replay, supply the registered source tree(s), Qwen captured rows and range files, native archives plus roundtrip.json, NumPy, and the recorded Zig 0.13.0 toolchain. The source argument accepts a single checkout containing the two fingerprinted upstream files, or a directory holding the three commit-named snapshots. The output argument requires a new path.

```text
python -B -X utf8 run.py --source <Halocline-source> --raw <public-bpw-replay> --archive <native-archive-validation> --zig <zig.exe> --output <new-receipt.json>
```

The five formatted TSV lines in ascending position order have UTF-8/LF SHA-256 `ba54ea3cdb04a06486da778d0117e86bfa17e0fe7b12b8b5e2814648ff3f5cd7`. The four registered rows alone have SHA-256 `765ac91cc3d51e2bfe0bd04d0aec5fd20acbce7eb20a5518e0bd0542a64cdd73`.
