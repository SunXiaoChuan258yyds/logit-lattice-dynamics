# Replaying an existing native teacher for the public Qwen3.5-4B comparisons

The evaluator compared three pairs matched in bits per weight. Predictions and sampling are in [PROTOCOL.md](PROTOCOL.md), with timing endpoints in [SERVICE.md](SERVICE.md). The original full-corpus means were already published. We selected 16 native chunks with 4 positions per chunk and one complete 383-position chunk. The two panels share four positions. All candidate evaluations use the same archived IDs and six fixed weights. The April card gave floating publisher names; the [history check](published-history.json) reconstructs the available versions and records the October differences. Numerical metadata, input and implementation revisions appear in [objects.json](objects.json) and the public [model card](https://huggingface.co/eaddario/Qwen3.5-4B-GGUF/blob/f2fa3acba8fd6dafdf49195117753b1eb789bd29/README.md).

## Core numerical tables

From this directory run `python -I -S -B recompute_bytes.py` for the physical byte table and paired chunk intervals. The compact Git checkout contains every necessary input for that calculation. `python -I -S -B tables.py` reaggregates the captured candidate scores and actual paired six-file service timings after the full trial. The public original score tables remain the zero-cost baseline when the question is identical.

The streaming [native archive utility](../native-archive/README.md) writes a score-preserving single file suitable for restoration and native llama.cpp use. Its single-chunk archive includes the original tokens. The smaller per-row comparison in this directory uses a common source identity and target directory for all arms. Extra header bytes appear in both ledgers and are accounted for separately.

## Public-source reconstruction

For heavy reproduction, use a checked-out project under a writable parent folder. The scripts place public objects, hashes, physical packets and captured arrays in `../public-bpw-replay/` relative to the repository root. Reuse the [project native runtime setup](../../README.md), including the pinned Windows CPU b13032 binaries in the sibling `native-cache/bin/`, the source `native-cache/upstream-perplexity.cpp` and Zig 0.13.0 at the location checked in [the oracle](../native-sufficiency/native_oracle.py). Use Python with NumPy and requests. The package and digest details are available from the [official pinned release](https://github.com/ggml-org/llama.cpp/releases/tag/b13032). The optional codec robustness control also needs libzstd, the Python LZMA module and zlib.

Run the following from this directory. If the connection requires an HTTP proxy, pass `--proxy <URL>` to the network stages. A full native reference download is unnecessary. Six original GGUF candidates together require approximately 16.6 GB, plus candidate outputs. Range recovery verifies the requested offset, byte count and object identity. Each acquired weight undergoes a complete SHA-256 check.

```powershell
python -B acquire.py metadata
python -B provenance.py
python -B acquire.py ranges
python -B weights.py
python -B verify_weights.py
python -B encode.py
python -B serving.py
python -B lossless_controls.py
python -B queue_forwards.py --rerun
python -B benchmark.py --output ./timing-repeat.json
python -I -S -B tables.py
```

From a new checkout with archived scores already present, `queue_forwards.py` can be used with `--rerun` to regenerate physical candidates and compare each frozen output rather than skip recorded work. Wall-clock receipts vary between runs. Keep rerun timings in a new path with `benchmark.py --output <file.json>` and compare to the archived timing ledger. A fast core replay uses the archived position-level measurements without running any neural network.

## Scope of the cost comparison

The author had already stored the native teacher archive. Direct numeric replay, a compressed but byte-faithful archive, a canonical score-preserving record and an active-ID serving record have different write, conversion and scan costs. We give the original raw file a zero creation cost for retrofit comparisons. The benchmark pays the compact writer once, uses common candidate outputs and checks every scoring field. Separate per-candidate reads and a single shared read are distinct services. Local warm-filesystem timings on a nonexclusive laptop do not identify the external evaluator's billing or hardware performance. The 16 chunks are the resampling units.

The original teacher native file uses decoded log probabilities and a strict activity threshold. Capacity guarantees for arbitrary future candidate logits, processor-specific IEEE equivalence, observed winners on this sample and the upstream full-corpus evaluations are different statements. [Machine proof](../native-sufficiency/budget.md) · [Independent proof audit](../native-sufficiency/independent-audit.md) · [Other operators' held-out forecasts](../native-holdout/RESULTS.md)

The six-client trial measures each client inside the separate-read arm. Its single-client ledger charges the entire writer to that one four-position request. For repeated six-client batches, the reported pooled break-even count uses the sum across chunks of median recurrent time saved and the sum of median writer costs. It assumes those measured costs repeat. A nonpositive recurrent saving has no finite break-even. Each run verifies the scored fields after stopping its timer. The historical-lookup, larger-file and always-targeted choices in the risk table are computed from the pinned source logs and actual GGUF file lengths.

The operating-system kernel build was 10.0.26300. The original environment receipt records the runtime label “Windows 10”. The host Win32_OperatingSystem caption identifies Microsoft Windows 11 Home (Chinese Edition), build 26300. Candidate forwards ran on the Intel Core Ultra 9 185H CPU with four threads and zero GPU layers.
