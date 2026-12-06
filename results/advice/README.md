# A reference-side budget index compiled before writing

The reference compiler had the clean row; the downstream verifier received an encoded budget index, vocabulary size, row address and random-access packed nibbles. It was launched as a separate standard-library Python process with isolated mode and site packages disabled. No values of clean logits, scale metadata, phase, probabilities or target labels are passed. The PDF explains the legal whole-row threshold assumption and what the index certifies. A trusted post-write label or seed gives a separate zero-read baseline conditional on the appropriate reference information.

The decision panel was locked on the public branch at `ae0afdb54eb1b69d9d6e45ea3ed22521cb5c7de3`. The 48 Federalist essays had already been used for deterministic trials. No phase outcomes were used to choose the index or the numbers in this lock. At each of two positions we generated four fresh randomized physical rows after all reference indices for that model were saved. Every checkpoint reproduced all 768 previously measured FP32 reference outputs byte for byte before we selected the 96 designated rows. [Protocol and thresholds](../../docs/ADVICE_PROTOCOL.md)

| Checkpoint | Correct by two / 384 | Max index | Primary rows with multiple verdicts / 96 | Mean downstream bytes with article 95% interval | Errors of most-probable constant |
|---|---:|---:|---:|---:|---:|
| DistilGPT2 | 384 | 7 bytes | 35 | 21.90 [16.28,27.79] | 23 |
| OPT-125m | 384 | 7 bytes | 36 | 20.21 [15.55,25.01] | 43 |
| Pythia-1B | 384 | 7 bytes | 56 | 31.81 [26.61,36.87] | 45 |

The one-shot byte means charge every index on every decision. Full U4 payload plus metadata is the comparison denominator; adding four bytes of row-address overhead gives fractions 0.082%, 0.077% and 0.114%. Real device transaction sizes can exceed the measured random-access file reads. Compilation consumed approximately 18–19 ms per row, on top of reference projection, under this run's CPU concurrency. No timings were extrapolated to another machine. Criterion-level outcomes, paired essay intervals, ambiguous subsets, four-write amortized costs, and diagnostics at .002, .03 and the per-row midrange budget are in [summary.json](summary.json). All three checkpoints satisfied all four registered criteria, including majority error above 1%. The midrange budget ensured both answers could occur, but does not make their probabilities equal.

The records CSVs hold per-draw SHA-256, true realized KL, both answers, block addresses, bytes and the registered document/position keys. The indices files hold the exact index bytes in hexadecimal in phase-boundary order. The payload receipts and inference receipts bind the full external numerical caches to the sources. Model parameters stayed fixed.

~~~sh
python experiments/advice_score.py
python tests/reference_index.py
~~~

To regenerate the clean rows, use the same pinned local model files and Federalist input as in the [partial-read panel](../partial/README.md). The standalone compiler and physical data replay, from the repository root, are:

~~~sh
python experiments/advice_logits.py --lock ae0afdb54eb1b69d9d6e45ea3ed22521cb5c7de3 --text FEDERALIST_FILE --distilgpt2 DISTIL_DIR --opt-125m OPT_DIR --pythia-1b PYTHIA_DIR
python experiments/advice_panel.py --cache build/strong-cache --model distilgpt2 --dest rebuilt/advice
python experiments/advice_panel.py --cache build/strong-cache --model opt-125m --dest rebuilt/advice
python experiments/advice_panel.py --cache build/strong-cache --model pythia-1b --dest rebuilt/advice
python experiments/advice_score.py --folder rebuilt/advice --write
~~~

The complete ZIP supplies these clean rows and physical payloads. The replay writes packets to the specified cache directory. Use a working copy when reproducing. Timings are measurements of each run and can vary; deterministic verdicts and output packet hashes are the regression targets.

The [same-budget retrospective baselines](simple-baselines.md) compare the chosen boundary coordinates with top-probability and phase-tertile probes. Nonadaptive reading of all boundaries kept all correct at a small increase in average bytes.
