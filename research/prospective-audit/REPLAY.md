# Native and tokenizer-vocabulary replay

## Reproduce the current paper

Run the full table replay from the repository root with a standard Python installation. Its receipt reports the UTF-8 output size, SHA-256 and count of completed tables.

```text
python -I -S -B -X utf8 verify_core_tables.py --tables
```

| Finding | Independent compact check | Original inputs for a deeper audit |
|---|---|---|
| One file for 32 new passages | Run [verify_pooled.py](selfrun-common-input/external-demand/pooled-transfer/verify_pooled.py) with Python. It reads the 3,072 recorded candidate/position values and checks the finite-population estimates. | [Registration, draw and forward receipts](selfrun-common-input/external-demand/pooled-transfer/RESULTS.md) |
| Seven released weights and a two-metric acceptance test | Run [independent_check.py](selfrun-common-input/external-demand/joint-release/real-menus/independent_check.py) with `python -I -S -B`. It reconstructs the exact counts and minimal encodings from 43,855 binary64 scores. | Run the same script with `python -B` and `--native` in the restored numerical workspace. It hashes 119 original arrays and teacher-word streams and rescored 1,666 endpoint comparisons. [Audit record](selfrun-common-input/external-demand/joint-release/real-menus/INDEPENDENT.md) |
| When KL cannot certify the top-token gate | Run the [independent margin checker](selfrun-common-input/external-demand/joint-release/margins/independent_check.py) with `python -I -S -B`. | `python -B independent_check.py --raw` in its directory checks all 512 supports and regenerates 528 selected candidate excesses. [Study inputs](selfrun-common-input/external-demand/joint-release/margins/INDEPENDENT.md) |
| Two full teacher archives | The table runner checks the per-packet census, sealed decisions and charged byte totals. | [35B original archive](selfrun-common-input/external-demand/native-holdout/whole-archive/RESULTS.md) · [27B writer, byte-counting control, restores and serving sweeps](selfrun-common-input/external-demand/native-holdout/paid-pilot/RUN.md) |

The measured native teacher inputs were downloaded from their public, hash-pinned references. Rebuilding a teacher archive from released scores and rebuilding a teacher model's forward pass require different inputs. The replays specify which one they execute.

## Verify the published tables from a fresh checkout

From the repository root, run the following with Python 3 and NumPy installed.

~~~text
python -B research/prospective-audit/verify.py
~~~

The command uses only versioned files and writes its results to the terminal. It rebuilds the four-cell cost and point-error table from the sealed per-document forecasts, directed outward bounds and revealed per-document dense KLs. It repeats 1,000 random orders per cell and the paired 10,000-draw accuracy bootstrap. It checks the gates against the recalculated table, including the grouped and uniform comparators. For the external sample it checks every model/article KL from its four individual observations, all 640 paired KL and NLL differences, five one-sided KL limits and five two-sided diagnostic NLL intervals. For the progressive cache it checks the released per-pair enclosures, dense winners, eight-bit certificates and the four primary gate decisions. For each adaptive oracle it checks the integer feasibility of its depth assignment and excludes allocations costing one unit less with integer knapsack arithmetic. A failed comparison gives a nonzero exit status. The evidence required for each calculation lives with its experiment in [results](results/), [native/predictions](native/predictions/), [native/results](native/results/), [native/adaptive/evidence](native/adaptive/evidence/), and [transfer/results](transfer/results/).

The raw capture instructions below are for regenerating the measurements. Running the table check above requires neither external text and weights nor logits, a GPU, a compiled llama.cpp runtime or a model service.

The prospective design is in [PROTOCOL.md](PROTOCOL.md). Its first Git revision is `98da1e7`. The context positions, document selection and full-output-axis contract are in `ddd1639`, and the candidate census correction is in `188d913`. The native code-bit controls are in `10131da`. The sealed packet-only prediction and dense verification methods are in `26a308e9a67fa825cbcc66bb658259c10dc26b4e`. Git ancestry records the order of these files locally. The individual prediction digests identify the pre-reveal predictions actually scored.

| Capture | Output coordinates used in all normalizations | Status in the study |
| --- | ---: | --- |
| Pythia-160M native | 50,304 | Primary, two corpus cells |
| Granite-4.0-350M native | 100,352 | Primary, two corpus cells |
| Pythia-160M tokenizer-ID sensitivity | 50,277 | Repeat on the same Pythia rows, documents and candidate files |

The last row shares all forward passes with the first. Each matrix keeps columns 0 through 50,276 inclusive. The writer recalculates probabilities, the ordering and every downward-rounded top-512 integer on that slice. The candidate scores also use the retained coordinates for their log-normalizers. The sensitivity contributes no extra library or corpus to the four primary cells.

## Inputs and capture

Use Python with NumPy and the matching CPU llama.cpp runtime. The [frozen inventory](frozen-assets.json) gives the upstream revisions and file SHA-256 digests. The [weight audit and preparation scripts](assets/README.md) document the census, GGUF tensor checks and controls. [corpus.py](corpus.py) builds the two source pools and filters prior overlaps. [capture.py](capture.py) verifies the file digests, deduplicates the candidate tensors according to the weight-inventory receipts, checks tokenizer agreement at each evaluated prefix, and materializes each four-row record. Its output includes the per-model capture receipts, the token IDs in input order, and the strict top-512 packet.

Run the following from the repository root. Parameters in angle brackets stand for local data or output paths. The two corpus sources are GUM development and Simple English Wikipedia. The downloaded GGUF files, dataset bytes, native CPU binaries and model-output arrays are external inputs.

~~~text
python -B research/prospective-audit/corpus.py --sources <corpus-cache> --old-panel <previous-panel.json> --output <documents.json>
python -B research/prospective-audit/capture.py --library <audited-weight-dir> --documents <documents.json> --dll <llama-cpu-dir> --capture <capture-root> --family pythia-160m
python -B research/prospective-audit/capture.py --library <audited-weight-dir> --documents <documents.json> --dll <llama-cpu-dir> --capture <capture-root> --family granite-4.0-350m
python -B research/prospective-audit/mask_pythia.py --capture <capture-root>/pythia-160m --output <capture-root>/pythia-valid-50277
~~~

The [sensitivity materializer](mask_pythia.py) authenticates the initial arrays and token manifest, verifies every retained FP32 row against its source view, and writes a distinct receipt and packet. The receipt lists input and output SHA-256 digests, NPY container and payload sizes, and the count of changed head IDs, ticks and complete packets. A valid-only bundle keeps the Pythia family identity and adds the vocabulary variant to `meta.json`.

## Frozen predictions and later dense verification

For each of the three rows in the table, set `F` to the corresponding capture folder, `P` to a separate public prediction folder, and `R` to a separate reveal folder. The [predictor](predict.py) reads the packet, metadata and candidate arrays. Its output binds the source and inputs by SHA-256. Retain `predictions.json` and `prediction-summary.csv` in Git before the dense verification. The source-sealed [synthetic check](synthetic_check.py) can exercise the full interface without any study data.

~~~text
python -B research/prospective-audit/synthetic_check.py
python -B research/prospective-audit/predict.py --capture F --output P
~~~

The verification entry points below support later reproduction after the prediction seal. The [revealer](reveal.py) checks the supplied prediction digest, input hashes, writer source, and byte-level reproduction of each teacher packet. It computes the full KLs and actual certificate trajectories. Use the corresponding masked capture for the tokenizer sensitivity. Include only the native Pythia and Granite reports in [the primary four-cell aggregation](combine.py).

~~~text
python -B research/prospective-audit/reveal.py --capture F --predictions P/predictions.json --prediction-sha256 <committed-prediction-file-SHA256> --output R
python -B research/prospective-audit/combine.py --reports <pythia-native-reveal>/report.json <granite-native-reveal>/report.json --output <four-primary-cells>
~~~

The source-equivalent b13032 16-bit evaluator and its 4/6/8/12/16-bit progressive controls have separate writer and reader scripts. They require their own v-specific output directories and byte accounting; the 50,277-token representation has odd-width padding. The directions and distinction from direct binary invocation are in the [native-cache replay instructions](native/README.md). The [historical random-pilot appendix](pilot/README.md) reuses the two earlier Qwen and LFM2 panels and supplies independent finite-population checks. Those historical panels are outside the prospective aggregate.

The subsequent 128-article transfer test uses two fixed actions, the full native vocabularies, and a separately salted article ranking. Its [manifest and scoring instructions](transfer/README.md) are bound by commit `8311d32`. Its five one-sided tests and paired next-token NLL diagnostics are separate from the four original corpus cells.

## Workload and measured cost

The two native families processed the same 24 GUM and 24 SimpleWiki documents in the primary study. Each GGUF file processed a 128-token prefix per document. Pythia used one reference and four distinct candidate tensor sets. Granite used one reference and three distinct candidate tensor sets. An input-token evaluation counts one tokenizer-specific token in one model call. Summing across files measures repeated work on the same texts.

| Measured workload | Original 48 articles | External 128 SimpleWiki articles |
| --- | ---: | ---: |
| Model files per article, including both teachers | 9 | 9 |
| Model/article forward passes | 432 | 1,152 |
| Input-token evaluations across all nine files | 55,296 | 147,456 |
| Reference positions for dense KL across two teachers | 384 | 1,024 |
| Candidate/position KLs across seven candidates | 1,344 | 3,584 |
| Observed next-token NLL terms across nine files | — | 146,304 |
| Summed Pythia model capture time, seconds | 57.735 | 1,730.0420 |
| Summed Granite model capture time, seconds | 100.031 | 543.1818 |

These runs made 202,752 input-token evaluations. Each external model/article score uses four KL positions and 127 actual next-token targets. The primary timings sum the per-GGUF capture receipts written by `capture.py`. The external timings sum the sealed [per-GGUF score receipt](transfer/results/score-receipt.json). The capture timers encompass different workloads and are elapsed times per file on the local four-thread CPU backend. They exclude corpus preparation, downloading, quantizing weights, subsequent score computation on stored arrays and bootstrap analysis. All forward passes used local weights. No model API charges were incurred. Electricity consumption and monetary hardware cost were unmetered. The Pythia 50,277-coordinate sensitivity reuses all prior forward passes.

| Teacher data per 24-document corpus | Pythia native | Granite native |
| --- | ---: | ---: |
| Full FP32 logit payload | 19,316,736 B | 38,535,168 B |
| Strict top-512 packet, 96 rows | 589,824 B | 589,824 B |
| Physical progressive four-bit prefix | 2,415,404 B | 4,817,708 B |
| Physical progressive eight-bit prefix | 4,829,996 B | 9,634,604 B |
| Physical progressive sixteen-bit file | 9,659,180 B | 19,268,396 B |

The nine primary FP32 arrays contain 501,448,704 payload bytes, of which 115,703,808 are teacher payloads. The two teachers' four top-512 cells total 2,359,296 bytes. On top of those packets, the fixed-incumbent top-512 rule read 20 and 13 complete Pythia documents on GUM and SimpleWiki respectively (16,097,280 and 10,463,232 B). It certified the two Granite cells before any complete record purchase. The progressive reader is a separate cache format. Its writer spent 3.12 s on native Pythia and 5.92 s on Granite. The eight-bit reader spent 32.01 s and 45.93 s respectively across both corpora. These figures come from the corresponding writer and prefix runtime receipts in [native/predictions](native/predictions/). Candidate arrays, metadata, one-time cache construction and reader data requests have distinct costs. The [adaptive results](native/adaptive/RESULTS.md) give initial bytes, logical read totals and measured lookup construction times for each cell. The [two-format accounting](native/two-format/RESULTS.md) gives cold-read totals including candidates and metadata.

## Inputs visible to each computation

| Entry point | Inputs the computation needs |
| --- | --- |
| `corpus.py`, `transfer/selection.py` | Pinned corpus, prior IDs and hashes. Transfer uses vocabulary-only tokenizer reads from both GGUF references and persists private token prefixes locally. |
| `capture.py`, `mask_pythia.py` | Capture loads each model individually and writes the FP32 output. Its top-512 writer opens the teacher array. Masking is a producer operation with access to every original array, including the teacher. |
| `predict.py` | Current candidate FP32 arrays, public metadata and the sealed strict top-512 packet. |
| `reveal.py`, `combine.py` | Reveal needs the prediction-file seal and access to teacher and candidate arrays. Combine uses only the two native revealed reports. |
| `native/panel_writer.py` | Dense teacher and public metadata. |
| `native/panel_reader.py` | Candidate arrays, public metadata, and the allowed byte ranges of the published packet. The comparator using complete rows reads its own allowed ranges. |
| `native/adaptive/compute.py`, `simulate.py` | Compute's offline mode uses all allowed progressive prefixes to derive a table. Simulation buys cells in that table. Physical replay uses candidate arrays, the sealed incumbent, a request schedule and actual byte ranges from the progressive file. |
| `transfer/score.py`, `transfer/evaluate.py` | Score verifies the Git seal, private token matrix, runtime and all nine weights before running the models. Evaluate uses the public manifest and public model/article score table. |
| `verify.py` | Frozen forecast summaries and receipts, document-level dense scores, paired native enclosures and transfer records, integer depth tables and witnesses. |

To regenerate an adaptive cell, use the same `F`, `P` and `M` as the native writer/reader, a separate output directory `O`, the sealed sparse forecast file `S`, and either corpus ID for `C`. Use a stem such as `pythia-160m-gum-dev` for `STEM`. The first command constructs all possible replies, and the last command issues physical byte requests against the progressive file.

~~~text
python -B research/prospective-audit/native/adaptive/compute.py --meta M --candidates F --packets P --sealed S --corpus C --output O/STEM-ticks.json
python -B research/prospective-audit/native/adaptive/simulate.py O/STEM-ticks.json O
python -B research/prospective-audit/native/adaptive/compute.py --meta M --candidates F --packets P --sealed S --corpus C --real-schedule O/STEM-real-schedule.json --output O/STEM-real.json
~~~

The maximum-conditioned reader is documented in [its proof and replay instructions](native/max_condition/README.md). The [Qwen study](qwen-stress/PROTOCOL.md) binds its 24 articles, five public model files, code, endpoints and file-size thresholds before the dense comparisons. [The maximum-condition extension](qwen-stress/MAXIMUM-EXTENSION.md) registers the additional reader after its development on the original four cells.

The [equal-size SmolLM2 comparison](smol-pair/README.md) uses the last 24 articles of the separate 128-article manifest, disjoint from the first 24 used for Qwen. The [row-witness replay](native/orbits/README.md) checks 10,560 transformed rows across both panels. The [independently compiled C++ check](native/orbits/UPSTREAM.md) compares all 768 original-writer row proposals at eight and sixteen bits for the two difficult pairs. To regenerate the figure from the small records, run `python research/prospective-audit/native/orbits/plot.py` in an environment with Matplotlib. The core table verifier needs only Python and NumPy.

The [universal-tail bound](native/universal_tail/README.md) verifies the three physical top-512 packets or uses their 480 published row aggregates for the portable calculation. The [publisher-preset study](external-tasks/PROTOCOL.md) freezes both families, four file pairs and all 96 LAMBADA document positions. Its [checker](external-tasks/verify.py) reconstructs every decision and deletion diagnostic from the packet forecasts and labeled observations. The optional raw replay also checks model and source hashes.

The [same-byte full-word alternatives](native/fullword/WITNESS.md) and [two-header mass reader](native/fullword/normalizer/README.md) distinguish strict and tolerance selection on the Qwen pair. Their compact checks are included in the core command. Separate optional commands regenerate the native alternatives, test all machine exponential inputs, and verify both directed endpoints from the physical files. The [TinyLlama fixed-budget protocol](tiny-deployment/PROTOCOL.md) and its [pre-inference amendment](tiny-deployment/AMENDMENT.md) document the original cross-tokenizer failure. The original historical top-512 lower bound and negative LFM2 forecast are preserved in the [forecast archive](../verification-cost/forecast/README.md).
