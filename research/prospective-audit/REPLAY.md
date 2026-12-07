# Native and tokenizer-vocabulary replay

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
