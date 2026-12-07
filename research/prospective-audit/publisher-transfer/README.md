# Cross-publisher Q4_K_M procurement

The fixed population comprises four checkpoints, three independent release catalogs and two text corpora. Each primary decision chooses one of three public executables at the same named quantization level. The accompanying pair decisions share the menu, teacher and documents. [Registered design](PROTOCOL.md) · [File and document inventory](inputs.json) · [Publisher attribution and metadata screen](sources.json)

The strict dense winner changed with checkpoint and corpus. Bartowski and mradermacher each won four of eight primary menus. Always selecting bartowski, the strongest fixed publisher under the registered KL criterion, incurred three material errors on three checkpoints. The progressive certificate selected the actual minimum on all eight. The same-budget midpoint and the full-code point also selected all eight minima. Qeval’s one strictly suboptimal selection stayed within the registered tolerance. Across all 128 primary, subsidiary and binary decisions qeval made zero material errors. The registered repeated-correction criterion against qeval was therefore unmet. [Eight-menu and observed-word tables](OUTCOMES.md)

Progressive certification read 40,954,720 bytes across the eight primary queries, compared with 61,223,776 bytes for direct certification. Summed local query times were 82.469 and 36.712 seconds. Over the 384 checkpoint/document decisions, the certified choices gave mean target-word NLL 4.97268 and 134 exact hits. Qeval gave 4.96034 and 133 hits. The registered deployment NLL and latency claims were unmet. [Measured costs](costs.json) · [Full outcomes](results.json)

## Reproduction

Use the pinned Windows b13032 CPU distribution, qeval source, scalar writer source, Zig 0.13.0 and UCRT numerical contract from the enclosing release. The scripts use the existing `external-tasks` readers and named tensor parser. Run from this directory. Default large working files live in a neighboring `publisher-transfer` directory alongside `prospective-checkout`. The local paths in `study.py` describe this layout. Configure the four variables below for a new output copy. The qeval interpreter needs the registered CPU PyTorch version and access to the same NumPy and PyArrow installation. The transfer receipt records exact model and library digests. The two source parquet files stay with their original repositories.

```powershell
# $raw       = working directory adjacent to prospective-checkout
# $lambada   = sibling external-tasks/lambada.parquet from the external reproduction
# $qeval     = pinned CPU Python interpreter with PyTorch
# $zig       = Zig 0.13.0 executable
python -B inventory.py $lambada "$raw/wiki.parquet"
python -B fetch_weights.py --work $raw
python -B run_capture.py preflight --work $raw
python -B run_capture.py capture --work $raw
& $qeval -B run_capture.py pack --work $raw --zig $zig
& $qeval -B read_packets.py
# Publish predictions.json and verify its remote digest before the next command.
python -B open_truth.py --prediction-sha256 $publishedDigest
python -B account.py
python -I -B verify.py --raw $raw
```

The text inputs are the frozen [LAMBADA parquet](https://huggingface.co/datasets/EleutherAI/lambada_openai/resolve/900124bf3b8235c6daf21033af9948b3f07346c4/default/test/default.parquet) and [WikiText parquet](https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/test-00000-of-00001.parquet). Place WikiText at `$raw/wiki.parquet` and the LAMBADA file at the sibling external-tasks path. The inventory reconstructs source-row and target hashes. Preflight rebuilds the exact native IDs used for every file. Each registered model/document attempt is journaled before calling the native decoder. A failed or incompatible candidate remains in every affected menu’s denominator.

The model-size limit concerns the deployed file. The evaluator’s teacher budget charges its actual qeval record and increments to its first certifiable native prefix. A three-way query shares each acquired teacher byte among its three contrasts. Stock and per-width point readers are independent physical reads. The shared-budget midpoint at the certificate’s stopping stage is a conditional diagnostic. The query ledger separates candidate-file loading, qeval, preparation and native execution; timings for the main and direct policies add the measured shared setup to each policy’s own physical read and computation. Model downloads, teacher-forward capture, packet creation, subsequent point diagnostics and dense validation remain separate. Small timing differences depend on host load and disk cache.

The eight primary three-way queries run sequentially on one reader. After these finish, at most two separate family processes execute the binary and shorter-window queries. Each comparison still performs its own physical reads and records its own elapsed time. Auxiliary timing sums can consequently include contention. The three-way comparison computes each candidate row’s partition enclosure once and uses it for both rivals.
