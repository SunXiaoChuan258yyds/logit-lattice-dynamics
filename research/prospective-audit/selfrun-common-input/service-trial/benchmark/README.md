# Reproducing the request service

Run these commands from the trial's Git checkout on the registered Windows x64 host. The source/weight and native capture steps are in `../acquisition/`. The pinned scalar writer, Zig, qeval source, Torch environment and llama.cpp DLLs use the paths in the parent common-input study. The live worker opens each model with four CPU threads, zero GPU layers and the original context size. Both scorer and sparse writer use one numerical-library thread.

```powershell
$py = "../qeval-env/Scripts/python.exe"
$trial = "research/prospective-audit/selfrun-common-input/service-trial"
$bench = "$trial/benchmark"
$raw = "../selfrun-service-trial"
$rec = "$trial/records"
```

The producer uses `captures/teacher.npy`, its capture receipt and `captures/rows.json`. It writes the 36 canonical document packets to `$raw/packets`. Commit the resulting seal before obtaining the seven candidate outputs. Supply the corresponding Git commit in `$packetCommit`. The forecaster verifies the packet manifest against that commit, reads only sealed packets and candidate outputs, and refuses any attempted file-open for a dense teacher or reveal.

```powershell
& $py "$bench/forecast.py" seal --work $raw --out "$rec/seal.json"
& $py "$bench/forecast.py" forecast --work $raw --seal "$rec/seal.json" --packet-lock $packetCommit --out "$rec/forecast.json"
```

Commit the entire forecast before the dense reveal or service measurement and supply its commit in `$forecastCommit`. Run the physical audit and timings sequentially with other experiments stopped. The audit checks every scalar producer byte, the pinned UCRT logarithm dispatch/function/tables, all offset words, top-head values/rank, both mass bands and peak bounds. `../audit_dense.py` independently checks action regret. For the older byte-for-byte and interval fixture, run `prior_fixture.py smol360` and `prior_fixture.py lfm350` with their archived arrays available.

```powershell
& $py "$bench/physical_check.py" --work $raw --seal "$rec/seal.json" --forecast "$rec/forecast.json" --forecast-lock $forecastCommit --out "$rec/physical-check.json"
& $py "$bench/service.py" --work $raw --seal "$rec/seal.json" --forecast "$rec/forecast.json" --forecast-lock $forecastCommit --out "$rec/timings.json"
& $py "$bench/prices.py" "$rec/timings.json" --json "$rec/timing-summary.json"
```

The timing JSON checkpoints completed jobs. For an interrupted run, preserve the partial JSON and diagnostics under a distinct run name before repeating. Verify an archived run with `prices.py` using the existing summary path. Full numerical results are local CPU elapsed seconds at the recorded timings. The summary reports three raw repeats and their medians. It stores actual logical packet bytes for each panel, plus the larger retained-FP32 comparator.

**Publisher work.** Each writer opens a fresh teacher model once for the six documents, performs its own forward and writes only its purchased representation. Model opening, selected-row inference, closing, communication and complete encoding/write timings are recorded independently. Each emitted pure, mixed and native document has to match the canonical receipt. The retained-FP32 writer serializes the same selected outputs with a 44-byte document header. The sparse writer needs the qeval runtime. The native writer needs the compiled scalar producer. Mixed uses both. Worker startup and the first native DLL initialization appear in the measurements.

**Consumer work.** All alternatives in a given request share one live return for each distinct candidate. The numerical partition stage is shared across certified alternatives and charged once per certified policy. Each policy performs its own packet read or teacher return. Each point policy is priced with its point decision alone. Each certified policy is priced with its interval decision, and an abstention triggers a fresh teacher and dense scoring of the union of unresolved alternatives. The complete batch shares comparisons across its 35 triples. No fallback computation is charged to certified menus when the whole batch clears. Every return is checked against the earlier capture outside the priced stage, and every new point/interval decision against the forecast. File hashing for the experiment's provenance and independent truth checks are outside the decision times. Packet digest and framing verification are inside the measured read. Physical reads can hit the operating-system file cache. Each model and inference context is newly opened. Per-stage system CPU busy fraction comes from Windows system counters; very short stages can lack a counter tick.

The standard-library timing replay sums the observed phase times. In each repeat, robust elapsed time is candidate live returns + candidate partitions + packet read (or direct teacher) + interval decision + any fallback teacher and scoring. Point elapsed time is candidate live returns + packet read (or direct teacher) + point decision. The incremental columns omit the common candidate live returns. The break-even reuse count is the smallest integer with cumulative median per-request savings strictly exceeding the measured upfront writer cost at that panel/request size, conditional on these service times persisting. Both the warm-runtime and charged-initializer figures are provided. Initial compiler/runtime setup is a process-level cost that can be shared across panels. The main trial does not perform deployment-specific monetary conversion.
