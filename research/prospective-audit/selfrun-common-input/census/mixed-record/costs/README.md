# Cost of buying one decision or a batch

This exploratory measurement prices two services on the original twelve documents and 24 positions. A point request returns a predicted action. A guaranteed request returns an action with certified regret at most 0.0001 nat on these positions. A batch buys the whole family in one request. Its menus share a teacher, candidate arrays, pair comparisons and the option to fall back. The original three-way requests are blocks 04/13/24 for Smol135 and 01/08/16 for Qwen05.

## Findings

The high-rate mixed record gives 78 additional deterministic certificates relative to the native record across the 468 legal menus. Buying both family batches requires exactly two teacher calls under either record. Smol still has 13 unresolved menus on mixed and 66 on native. Qwen still has four on mixed and 29 on native. Pure top-k requires one call across the two batches, for the 37 unresolved Smol menus. On the original single menu, all three readers call the teacher for Smol and all three can skip it for Qwen.

The measured batch certificate calculations account for much of the difference in elapsed time. The first Smol batch took 2.96 s for direct dense certification, 44.41 s for pure top-k certification with fallback, and 40.87 s for mixed certification with fallback. The corresponding Qwen times were 21.77 s, 113.71 s and 97.46 s. For the Qwen single menu, the first direct, pure top-k and mixed guaranteed services took 8.49 s, 6.49 s and 6.62 s respectively. These comparisons concern this host, implementation and request granularity. A changed buyer workload, reader kernel or teacher deployment needs a fresh measurement.

For the two batch requests the native guaranteed reader took 17.68 / 14.59 s on Smol and 64.27 / 67.86 s on Qwen (first pass / repeat). All three point-only readers finished sooner than the direct dense point service on every measured request and pass. The complete table also shows prices for a resident teacher. [First and repeated request times](TIMES.md)

## What the clocks cover

The primary table assumes the candidate FP32 arrays are available in RAM and the evaluator libraries are loaded. Each dense or fallback forward opens the original GGUF with llama.cpp CPU (four threads), evaluates the twelve original token sequences, extracts the two registered positions from each, and closes the model. Each rerun is compared bit-for-bit with the archived 24-row array outside the timer. Candidate-only partition work uses one numerical-library thread and is charged once per guaranteed request. The direct point reader computes all requested dense KL differences. The direct guaranteed reader uses outward dense KL intervals and their differences, so it can return a guaranteed action without running the point reader.

For a point service, add packet authentication and decoding to the point calculation. For a guaranteed packet service, add packet authentication and decoding, candidate partitions, and the full corresponding interval kernel. Whenever any menu abstains, add one teacher open/forward/close and one measured dense calculation on the union of candidates for just those menus. Either service can be bought independently. Pre-existing point scores, certificate tables and archived teacher logits supply validation data only for the primary test. Repeating a menu does not trigger another teacher call within a request.

The native and mixed point scores normalize candidate logits in binary64. The pure top-k point reader runs the pinned Torch qeval source at its original precision. Native bounds use the existing paired peak-box algorithm. Pure top-k and mixed use the pinned AVX2 allowance. All three authenticating readers include packet SHA-256 validation and decoding in the read stage. For the sparse reader the archived computation first averages within a document. The mixed and native records directly average all position bounds. Each native bound and each evaluated sparse or mixed bound is checked at both endpoints against the frozen record.

The resident-teacher scenario drops the measured model open and close stages. OS pages were already touched by input hash checks before the first measurement, including the weight file. The second pass uses the same worker, newly opens the GGUF, and rereads its packets. These are first/repeat measurements with a warmable page cache. Model paging that still occurs during a forward is included. The candidate file read and package or runtime initialization appear in the raw traces. Cold Python process launch, publisher cache construction, candidate generation, OS-cache flushing, network transfer and monetary prices are outside this conditional request.

The primary protocol was fixed before timing in Git blob `07b494b2c77d90202bea3b4376f1a5e4d927dba2`. The native supplement was fixed before its reader ran in blob `0163e8d67c6faf15577f43688d7dd48e04fab210`. Each certificate that first takes more than 120 seconds for an entire batch is measured once under the protocol. The trace retains the other repeated stages and records the reason for the omitted time. No hardware-level cold-start or confidence interval was measured.

The first native/Torch co-loading attempt exited with status 3 at OpenMP runtime initialization (libomp.dll and libiomp5md.dll). No completed observation from that attempt is used. The successful implementation isolates the native teacher in its own process and records its wall and CPU times there. The harness copies the resulting matrix back to the scoring process outside the service timer. The two stages can instead consume the same in-process tensor in an implementation with compatible numerical runtimes. Times for a direct dense forward and for an otherwise identical packet fallback share one measured forward per trial. The actual fallback scoring kernel runs on its own candidate subset. The supplemental native jobs reuse those same verified reference arrays and measured forwards.

## Shared inputs and host

| Family | Candidate files, single / batch (bytes) | Frozen teacher GGUF (bytes) | 12 native records (bytes) | 12 pure top-k records (bytes) | 12 mixed records (bytes) |
|---|---:|---:|---:|---:|---:|
| Smol135 | 14,156,160 / 99,093,120 | 270,885,952 | 1,180,368 | 1,180,272 | 1,180,368 |
| Qwen05 | 43,757,952 / 218,789,760 | 994,156,864 | 3,647,184 | 3,646,992 | 3,646,992 |

These are logical file lengths, including framing. Reading a memory-mapped GGUF can charge part of its weight access to the forward stage. A single request reads three candidate arrays and shares three pair differences. The Smol batch uses 21 arrays and 147 distinct pairs. The Qwen batch uses 15 arrays and 75 pairs. Physical disk traffic and DRAM traffic were not instrumented.

Reading the previously captured candidate files cost 0.006–0.013 s for a Smol single request and 0.061–0.155 s for the batch. The respective Qwen ranges were 0.020–0.036 s and 0.102–0.181 s. Loading the llama.cpp library took 0.127–0.210 s and initializing the pinned Torch qeval reader took 3.076–4.780 s in the fresh primary processes. Torch startup matters for a one-shot qeval point consumer. Neither the NumPy-only interval reader nor the native/mixed point reader needs Torch.

The Windows 11 machine has an Intel Core Ultra 9 185H with 16 physical cores and 22 logical processors. It reported 39% CPU load before the run. In a 2.11-second Qwen batch sample, 30 active non-Python processes consumed 6.73 CPU-seconds and Python processes consumed another 5.73 CPU-seconds. The runs shared the user's live machine. The raw JSON retains separate wall, user and system times, including child-process CPU for the native forward. See `host.json`.

## Reproduction

Run from the forward checkout using the frozen llama.cpp installation, qeval source, Python/Torch environment, weights, candidate arrays, and physical packets adjacent to it as in the parent study. Choose an empty output directory to preserve the original receipts. The price calculation only needs Python 3.10 or later and the eight small measurement JSONs.

```powershell
$study='research/prospective-audit/selfrun-common-input/census/mixed-record/costs'
$run=New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString()))
$python='../qeval-env/Scripts/python.exe'
foreach ($request in 'single','batch') {
  foreach ($family in 'smol135','qwen05') {
    $prefix=Join-Path $run "$family-$request"
    & $python "$study/measure.py" --work ../selfrun-common-input --family $family --request $request --out "$prefix.json"
    if ($LASTEXITCODE) { throw "Primary run failed" }
  }
}
foreach ($request in 'single','batch') {
  foreach ($family in 'smol135','qwen05') {
    $prefix=Join-Path $run "$family-$request"
    & $python "$study/measure_native.py" --work ../selfrun-common-input --family $family --request $request --reference "$prefix.json" --out "$prefix-native.json"
    if ($LASTEXITCODE) { throw "Native run failed" }
  }
}
& $python "$study/prices.py" --root $run --markdown
```

For the saved run, `python prices.py --markdown` prints the table and `python prices.py` gives the same prices with wall, user and system seconds. The reader names in these outputs are `native` for the progressive b13032 prefix, `pure` for the matched top-k record, and `mixed` for the shared-header record.
