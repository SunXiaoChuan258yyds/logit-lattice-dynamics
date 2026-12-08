# A streaming archive for llama-perplexity

[native-archive.pyz](native-archive.pyz) packs an existing native `_logits_` file and restores a file that the published llama.cpp CLI can read directly. The current encoder is 1.1 and uses wire format `NKARCH1`. The zipapp contains the writer, reader and the existing [row codec](../cross-evaluator/codec.py). It requires Python 3.10+ and NumPy. Copy the single zipapp to the machine that holds the native file.

```powershell
python native-archive.pyz pack teacher.logits teacher.nka
python native-archive.pyz restore teacher.nka restored.logits
llama-perplexity -m candidate.gguf -c 768 --kl-divergence --kl-divergence-base restored.logits
```

Use a compatible candidate model and a CLI context at least as large as the context stored in the source. To recover every byte of the original native file, select the lossless mode.

```powershell
python native-archive.pyz pack --mode lossless teacher.logits byte-exact.nka
python native-archive.pyz restore byte-exact.nka byte-exact.logits
```

Each command prints the dimensions, physical byte counts and SHA-256 fingerprints. The input and output must be different paths. The encoder validates the native layout and writes a checksummed archive. The decoder verifies the archive and reconstructed native stream. Both write a temporary sibling and atomically replace the requested output on success. When restoring an existing output, allow space for a complete new native file in the destination directory. The delivered [archive.py](archive.py) runs the same commands in the checkout. [build_tool.py](build_tool.py) rebuilds the portable copy from the two source files.

## Semantics and byte layout

The default mode keeps the complete 20-byte little-endian native header, every signed 32-bit token ID, both FP32 values of every row header, the target code and the first highest-scoring token. For vocabulary size \(V\) it keeps the original odd-width padding word. All rows appear in native order. On each chunk of context \(c\), positions `c//2` through `c-2` use the next token from that chunk's stored table.

For the pinned evaluator, the default transform keeps all teacher words with decoded log probability strictly above −16 and the words needed for labeled diagnostics. Version 1.1 retains the entire row if the maximum from the binary64 multiply/add rounded to binary32 is at most −16. Otherwise a one-step guard around the threshold protects fused and unfused decoding. The recovered dense row can be passed to the unchanged native scoring routine. The original quantized values at discarded coordinates cannot be inferred from the effective packet. Select lossless mode for queries that need those values. [Pinned decoding and scoring source](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/tools/perplexity/perplexity.cpp#L195-L247).

The wire starts with eight bytes `NKARCH1\0` and one ASCII mode byte (`E` or `L`). The native header and complete token table follow verbatim. Each row contributes a little-endian uint32 length and an existing row packet consisting of a tag, the eight native row-header bytes, and its body. The shortest of four representations wins: literal words, DEFLATE of words, DEFLATE of byte planes, or DEFLATE of a bitmap and planes of nonzero words. The footer contains `NKEND01\0`, the 32-byte source SHA-256, the 32-byte restored-native SHA-256, and the 32-byte SHA-256 of all preceding archive bytes including both fingerprints. The JSON report also gives the SHA-256 for the complete archive, checksum included. These checks detect corruption. An external trusted fingerprint is needed to authenticate the archive's origin.

Encoding and decoding use memory proportional to one vocabulary row plus bounded token-table buffers. Encoding reads target IDs back from the exact table already written in the archive. Restore checks declared dimensions, token bounds, decoded lengths, compression stream boundaries, hashes and end-of-file before publishing the output. In lossless mode it also verifies that restored and original fingerprints agree. The package test covers two chunks, odd context and vocabulary, distinct target positions, a nonzero padding word, all four row modes, truncation, corruption, preservation of a previous output and use of the portable zipapp from an isolated working directory. [Tests](test_archive.py).

## Public single-chunk validation

The input is zero-based chunk 147 of the public eaddario Qwen3.5-4B native artifact, revision `f2fa3acba8fd6dafdf49195117753b1eb789bd29`. The fixture verifies the public object's header range and the 32 previously retrieved row ranges against the pinned manifest. It changes the chunk count to one and copies all 768 token IDs of this chunk and its 383 scored rows. The reconstructed source SHA-256 is `f5fc68364d0cdbb5b3f039c0392216d367a47203c7145199f5d48dfda92a618e`. Only this 190 MB fixture was rebuilt. The 73,424,632,836-byte public object remains represented by its immutable Hub fingerprint and the verified ranges. [Public teacher object](https://huggingface.co/eaddario/Qwen3.5-4B-GGUF/blob/f2fa3acba8fd6dafdf49195117753b1eb789bd29/logits/Qwen3.5-4B.logits), [manifest](../cross-evaluator/ranges.json).

| Complete file | Physical bytes | Fraction of native |
| --- | ---: | ---: |
| Original native file | 190,219,276 | 100% |
| Full-lossless archive | 10,820,003 | 5.688% |
| Score-preserving archive | 5,999,815 | 3.154% |
| Restored native file, either mode | 190,219,276 | 100% |

The 5,999,815-byte archive saves 44.55% relative to the full-lossless compressed control on this chunk. All figures charge the complete native token table. Both archives additionally charge the 9-byte prefix and 104-byte footer. The source and full-lossless restoration share the same SHA-256. The effective restoration's SHA-256 is `7d3a98119bb479d8ff4e973d2f96b73b184978cd0953db3181cf8e0a4a0cdbae`. An independent invocation of the original 1.0 zipapp under isolated Python reopened the physical 5,999,815-byte archive, restored all 190,219,276 bytes and reproduced that hash. These are single-chunk sizes. [Portable tool receipt](portable-check.json).

The published Windows x64 CPU build b13032 reads these files through its normal `--kl-divergence-base` entry point. It loads the actual Q4_K GGUF with SHA-256 `017c00267458fc28614ec6b783e8e901f64e01b75bcb307fae658a9e1e4bd5be`. Each invocation evaluates the entire 768-token context on CPU with two inference threads, two batch threads, one sequence, logical batch 768 and physical batch 64. The entire process inherits affinity to the same two logical CPUs, including the upstream score workers that choose their own worker count. The uncompressed console bytes for both invocations are retained inside the two gzip files. [Official b13032 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13032), [public candidate file](https://huggingface.co/eaddario/Qwen3.5-4B-GGUF/blob/f2fa3acba8fd6dafdf49195117753b1eb789bd29/Qwen3.5-4B-Q4_K.gguf).

The original and effective-restored files produced identical values on all 35 CLI score lines: the per-chunk line and each of the 34 end-of-run metrics. All 54 printed numeric fields matched, counting the chunk ID; maximum difference was zero units in the last printed place. Mean KLD was 0.021221 ± 0.002695, candidate PPL 6.462114 ± 0.744589, base PPL 6.360049 ± 0.734133, log-loss correlation 99.58% and top-token agreement 91.384%. The two wall times were 368.620 and 289.816 seconds under concurrent load. The validation compared local EXE/DLL bytes with the digest-verified official ZIP, independently hashed the model, and checked every one of the 383 packets in each encoding against its prior per-row fingerprint. [Full side-by-side values and commands](cli-check.json), [original CLI log](chunk147.cli.log.gz), [restored CLI log](restored.cli.log.gz).

The independent scalar test reopens the same native files against 383 previously saved FP32 candidate rows from the four-thread direct-library forward. It compiles the pinned per-token scoring routine separately with FP contraction disabled, Windows UCRT math and sequential per-row accumulation. The original and effective native inputs gave exactly the same 12 IEEE fields on every position. Its mean KLD was 0.02122140502787522. The distributed CLI runs its own forward graph and compiled scoring kernels, schedules workers and prints rounded summaries. The CLI comparison establishes parity at its printed precision; the 4,596 per-position bit checks apply to the independent scalar evaluator. Its DLL hash, compiler flags, candidate-array fingerprint and per-token result-stream hash are recorded. [Scalar results](scalar-check.json), [per-token source and arithmetic](../native-sufficiency/README.md).

## Arithmetic and version boundaries

The two official CLI invocations above used encoder 1.0 (SHA-256 `babca2eff9782f950c02dc6417f30df76d102b60acf7fd8a05177ae0977c6d32`). Encoder 1.1 (SHA-256 `20afc94e0cebcb9d5b3cc2f383ee6a2c88b8c8efa71e5d1fca6d6740dc3dc240`) was run on the same 383-row file. Its physical effective archive and restored native file have exactly the earlier SHA-256 values. Across all 443 archived public positions the smallest surrogate maximum was −3.31257, so no row invoked the new fallback. No new model forward was needed. [Versioned replay](public-v11.json).

**Changing contraction can change a decision.** On a genuine five-token b13032 writer row, word 2177 decodes to −16 with two rounded FP32 operations and to −15.999999046325684 with a single fused operation. For two synthetic candidates differing only at this word, the same C++ routine gives a KLD tie with contraction off and a gap of 0.00046094451 with contraction on. The original and effective rows agree within each tested build, including the one Clang fast-math build. A sparse list frozen to the unfused strict predicate omits word 2177 and cannot be reused as that fused scorer. AVX512, ARM and alternate math libraries were not executed in this audit. In the official Windows x64 score DLL the two cutoff checks load the word, execute separate `mulss` and `addss`, compare against −16, and skip on equality (RVAs `0x15123`, `0x151d6`). The CLI scoring DLL and the GGML inference backend are separate build targets. AVX2 or AVX512 advertised by a backend alone does not fix the scorer arithmetic. Cross-architecture model forwards, vector math libraries, fast-math rewrites and worker reductions can change numerical values. The bitwise guarantee within a build assumes the same candidate row, active terms, math functions and addition order. [Target definition](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/tools/perplexity/CMakeLists.txt#L1-L19), [reader and worker reduction](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/tools/perplexity/perplexity.cpp#L223-L288), [Clang floating-point options](https://clang.llvm.org/docs/UsersManual.html#controlling-floating-point-behavior).

**The 1.0 first-maximum failure.** In an all-inactive row the exact fused value for word 32776 lies only $2^{-56}$ above a binary32 midpoint near −17. Rounding first to binary64 and then to binary32 misses its tie with word 65535. On the original four-code projection and its 1.0 and 1.1 restorations, the compiled fused scorer returned same-top indicators 1, 0 and 1. All three KLD values are zero. The projection embeds in a physical writer row of vocabulary 24,154,953: all omitted logits equal the known minimum. Its header is obtained from an exact grouped sum of the original writer's FP32 exponentials; the full matrix was not materialized. In 1.1, the whole row survives when the surrogate maximum is at most −16. Otherwise the true fused maximum is at least −16: binary64 followed by binary32 can differ from directly rounded FMA by at most one adjacent binary32 value. Every token tied for that true maximum therefore falls within the existing one-step guard. This argument assumes finite, round-to-nearest IEEE arithmetic and the stated expression tree. [Original failure, compilation modes and corrected outputs](arithmetic-boundary.json).

A reader that widens the cutoff needs an additional check. In the same five-token example a second word originally decodes to −16.48145294, while its replacement decodes to −16.53150177. With a counterfactual cutoff of −16.5, the first value is active and the second is absent; the calculated change of its contribution under the two candidate logit levels is 0.00028481044 versus zero. This is a modified scoring rule. A cutoff at least −16 uses a subset of the guarded words under the specified arithmetic. [Deterministic boundary check](arithmetic_boundary.py).

## Reproduce the measurement

From this directory in the checkout with the pinned ranges, weights and official binary installed:

```powershell
$store = Join-Path (git rev-parse --show-toplevel) '../native-archive-validation'
python -B fixture.py (Join-Path $store 'chunk147.native')
python -B roundtrip.py
python -B cli.py chunk147
python -B cli.py restored
python -B receipt.py
python -B scalar_comparison.py
python -B test_archive.py
```

The two CLI processes run sequentially. The measurement scripts limit their work to two logical CPUs; their wall times describe this workstation under concurrent load. The source bundle includes neither model weights nor full native matrices.
