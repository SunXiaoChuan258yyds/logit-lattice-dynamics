# Does the GUM menu transfer to Simple English Wikipedia?

The six-file GUM result reproduced exactly. On the registered SimpleWiki holdout neither prediction succeeded. For the fixed three teachers and three candidates, 0 of 24 document means passed each binary comparison and failed deterministic choice on the triple at 0.0114 nat. No document had a positive interval at any tolerance. All 96 single positions and the complete panel also had zero positive intervals. The holdout concerns this fixed comparison and corpus.

## Independent GUM forward

The six files were opened individually from the existing immutable archive. Each GGUF matched the original full-file SHA-256. Four-thread llama.cpp CPU inference on the original 128-token prefix of GUM_speech_austria reproduced every bit of the 248,320 returned logits in each of the six source arrays. All 30 non-self native scores matched the separate GUM cross-score ledger bitwise. The native reference loop used the original target argument 0. An independent sparse implementation used the actual next token; their binary64 KL outputs matched. The native statistic uses the b13032 quantized teacher record and active probability threshold. [Forward receipts](gum-forwards.json) · [Score comparison](gum-score-check.json) · [Native ledger](gum-native.json)

The teacher cell is BF16 control, rom and unsloth. Choose among artemis, importance and static. At 0.0114 nat each pair has a qualifying deterministic file.

| Pair | File chosen | Worst excess in nats |
|---|---|---:|
| artemis, importance | artemis | 0.0052184482 |
| artemis, static | static | 0.0083916762 |
| importance, static | importance | 0.0100296515 |

On the triple the best deterministic choice is artemis, with worst excess 0.0127588606. The other two choices also exceed 0.0114. Enumerating every pair and every legal menu across all six released files reproduces the same endpoints. When a file is offered it is excluded as a hidden teacher. For an action lottery selected after the query, weights 0.2853062224, 0.3204660077, 0.3942277699 on artemis, importance and static attain triple value 0.0068543447. An exact rational least-favourable prior on control, rom and unsloth has weights 0.2240115103, 0.3719808452 and 0.4040076445 to printed precision. The maximum randomized two-file value is 0.0057743697. The JSON contains full rational certificates and an individually checkable distribution for each pair. [Decisions and certificates](gum-decisions.json) · [Comparison figure](gum-decisions.pdf)

## Registered holdout

The registrar examined model and text metadata and committed the fixed C, D, tolerance 57/5000 and the two prospective predictions before accessing cross-teacher scores for this task. The prior study had run these same weights on SimpleWiki for its own BF16-teacher questions. Its six binary32 arrays were already public in the previous project release. They were originally captured with identical 128-token input selection, at indices 64, 80, 96 and 112 for each of 24 articles. Each original four-position article mean is one decision unit. The 24 articles are the single original panel. The common GUM and SimpleWiki six-file identities were confirmed. Comparing the full text, the 128-token prefix and all 32-token contiguous windows of the selected prefixes found no match across the two 24-document panels. [Protocol](PROTOCOL.md) · [Metadata sealed before scores](metadata-before-scores.json) · [Git registration bundle](protocol.bundle) · [Earlier SimpleWiki source](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.simple)

| Decision on the 24 complete documents at 0.0114 nat | Three fixed candidates | All six files |
|---|---:|---:|
| Every pair and the triple / all menus pass | 5 | 3 |
| Some pair fails and the triple / some menu fails | 15 | 21 |
| Some pair fails and the full triple passes | 4 | 0 |
| Every pair passes and the triple / some menu fails | 0 | 0 |
| Any positive interval over continuous tolerance | 0 | 0 |

The triple can be easier than one of its pairs because adding a third file gives the reader an additional possible action. On 9/24 documents the fixed-triple full and binary thresholds coincide exactly; on 15 the triple threshold is smaller. The whole-catalogue maximum ranges over all legal sets, including each pair, and equals the binary maximum on all 24 documents. On the pooled panel both deterministic scopes yield B = F = 0.0240613647075861 nat. The optimal mixed decision on the pooled fixed triple has expected excess 0.01557393784954375. The data represent an exhaustive account of these 24 texts, with repeated rows within a document. [All article and position results](holdout-all-units.csv) · [All exact decisions](holdout-decisions.json) · [Document plot](holdout-documents.pdf) · [Source scores](holdout-native.json)

## Reproduction

From the repository root, enter `research/prospective-audit/selfrun-common-input/external-demand/natural-menu-audit/gum-replica` before running these commands. CHECKOUT, RAW, INPUT_ZIP, GUM_ARRAY_DIRECTORY, ZIG_EXE and OUT denote paths on the machine running the experiment. Use absolute paths for the native inputs and separate output directories where provided.

The standard-library verifier checks all exact deterministic endpoints using teacher-wise contrasts and independently certifies each action lottery by matching primal and dual feasible values. Run it on the delivered evidence with Python 3.10 or newer. The collector needs the historical Windows x64 CPU runtime, pinned Zig executable and source tree. The original GUM design and score ledger live at research/prospective-audit/selfrun-common-input/external-demand/natural-menu-audit in the subsequent checkout, with the unchanged historical scoring and capture implementations bound to c9333c17839f61690004985972fb17619f7cd497. The ZIP path can be passed with --archive. Fresh inference extracts and verifies one GGUF at a time inside a unique private working directory and deletes its temporary copy after closing the model. Maximum staged weight is 1,516,744,736 bytes. The holdout collector streams six corresponding archive rows without extracting the NPY arrays to disk.

~~~sh
python -I -S -B check_decisions.py
python -B replicate.py forward --repo CHECKOUT --archive INPUT_ZIP --gum-raw GUM_ARRAY_DIRECTORY --raw-base RAW --zig ZIG_EXE --output OUT
python -B replicate.py holdout --repo CHECKOUT --archive INPUT_ZIP --raw-base RAW --zig ZIG_EXE --output OUT
python -I -S -B decisions.py gum OUT
python -I -S -B decisions.py holdout OUT
python -I -S -B check_decisions.py OUT
python -B plot_results.py OUT
~~~

The holdout collector reads `RAW/qwen-stress/private-tokens.npy` and verifies every prefix against the registration before using it for target IDs. Both native stages read the runtime and source from `RAW/native-cache`. The collector verifies the registered Git objects directly when available and can also recover them from the supplied protocol.bundle in a temporary Git repository. [Native collector](replicate.py) · [Exact optimization and tabulation](decisions.py) · [Independent verifier](check_decisions.py) · [Plot source](plot_results.py) · [Registration](PROTOCOL.md)

