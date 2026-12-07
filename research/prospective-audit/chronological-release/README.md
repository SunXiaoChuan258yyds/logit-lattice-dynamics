# Replaying the later-file audit

The [registration](PROTOCOL.md) and [release dates](sources.json) identify two independent historical archives. The Qwen archive contains outputs from the published BF16 model evaluated by the upstream uploader on HIP. Its stored rows are FP32. The 2021 ONNX conformance fixture contains one complete sequence and eight FP32 distributions. Its eight input tokens decode to “Here is some text to encode Hello World”. We replayed their original measurements from before these candidate files appeared. The compressed packets were first produced for this study after registration. The historical uploader could have retained the original dense object, and both archives remain public.

The chronological evidence uses the first reachable publication of each exact object at its registered path. All four Qwen primary files have a different full tensor inventory from one another and from each of the five earlier Qwen artifacts. The earliest primary file arrived in its registered catalogue a little over nine hours after publication of the external teacher. The three later redistributions of the older Unsloth file count as listings and carry the March tensor payload.

The older 62,119,731,200-byte transfer experiment used a different Flash-Next checkpoint. Its teacher and two EXL3 candidates already coexisted in the source archive. The official safetensors inventory for that checkpoint lists 179,999,981,459 parameters. Two later release catalogues do exist. A separate metadata check found a 128,590,137,120-byte two-part NVFP4 release by danbev and a 147,207,127,040-byte Q2 file by jucee. Neither pair of files was run in this study. The original Flash-Next comparison cannot supply the new small-checkpoint results. [Official Flash-Next revision](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa) · [danbev files](https://huggingface.co/danbev/Qwen3.8-Flash-Next-GGUF/tree/1a93679a0d4cd52dd00e8279c37aecb6fddccf1e) · [jucee files](https://huggingface.co/jucee/Qwen3.8-Flash-Next-GGUF/tree/6dffb980a4bd9e82fd3c6baa22b8af81cc41d301)

## Compact replay

From the repository root, run the following after the two numerical locks and reveal. The first command needs only Python's standard library and the files in this directory.

```powershell
python research/prospective-audit/chronological-release/verify.py
python research/prospective-audit/chronological-release/report.py
```

## Raw replay

Keep the original market worktree as a sibling of `chronological-release/` in `build/market-next/`. The Qwen range NPY files, their authenticated HTTP receipts and the five metadata files remain in the earlier `build/q35-market/{teacher,metadata}` tree. Restore the other names using the post-reveal [raw manifest](raw-index.json). The `tokenizers/` directory contains the source tokenizer JSONs for Qwen revision `2fc06364715b967f1860aea9cf38778875588b17` and GPT-2 revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`. The four original GPT-2 F32 normalization vectors and header come from byte ranges in that revision's `model.safetensors`; their offsets and hashes are in `tokenizers/gpt2-anchors.json`. The probes in `reference/` are from the pinned 2021 Model Zoo tarball. The held-out output is the protobuf's `raw_data` array of shape [1,1,8,50257].

The uncompressed verification reads the original Qwen HTTP ranges and original GPT-2 protobuf. It compares the independently normalized historical logits with every saved candidate position. Candidate forward passes require the same Windows llama.cpp b13032 CPU release and four threads. The physical native writer requires the Windows UCRT and Zig 0.13.0 (executable SHA-256 `2e44af5bbf7a72ef8cbdae370284687c95d65a19affa469d2ad0364d905b8e84`). The qeval calculation uses the previously pinned reader source and environment in the adjacent `prospective-corpus/` and `qeval-env/` directories.

```powershell
$study = "research/prospective-audit/chronological-release"
$py = "../qeval-env/Scripts/python.exe"
& $py "$study/verify.py" --raw
```

Each raw stage has its own entry point. Supply the private historical archive to the earlier-weight comparison and the locally verified Zig binary to the writer. For a fresh replay restore original receipts and weights, keep outputs in a separate working copy, and retain the sealed JSON files for comparison.

```powershell
& $py "$study/archive.py" --proxy http://127.0.0.1:10808
& $py "$study/earlier_weights.py" --zip $originalArchive
& $py "$study/teacher.py" --zig $zigBinary
& $py "$study/replay_writer.py" $zigBinary
& $py "$study/capture_all.py"
& $py "$study/predict_late.py" gpt2
& $py "$study/predict_late.py" qwen
```

The rank-only oracle is timed separately from the dense audit. It reads and hashes the physical teacher and candidate arrays, computes one score order, sends one byte to a fresh subprocess in an empty directory, and checks every nonempty menu. The decoder has only the shared labels and encoded order. The candidate-blind writer was separately replayed to an empty temporary output directory with Python reads of the current catalogue, candidate files, outputs and earlier packet files denied. All twenty packet, metadata and manifest digests matched.
