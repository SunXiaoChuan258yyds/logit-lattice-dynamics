# Pythia four-letter menu audit

On one MMLU prompt, a choice among three historical Pythia files can fail although all 28 pairs from the eight-file catalogue pass. The prespecified tolerance of 0.0001 nat produced zero such failures. The positive example occurs in the prespecified sweep over tolerances. It uses the conditional next-token distribution over the four answer letters. [Pythia, ICML 2023](https://proceedings.mlr.press/v202/biderman23a.html) · [Open LLM Leaderboard evaluation methods](https://huggingface.co/blog/open-llm-leaderboard-mmlu)

## Results

Each July 19, 2023 run evaluated one of the eight original deduplicated-Pile Pythia sizes. For each offered menu, the possible teachers are all eight identities outside that menu. The reader chooses one file for the entire evaluation unit. Its excess for a teacher is its average forward KL minus the lowest average forward KL available to that teacher. We minimize the worst excess over eligible teachers and repeat the calculation separately for each pair.

| Unit | Units | Positive ternary interval at some tolerance | Global worst menu exceeds global worst pair |
|---|---:|---:|---:|
| All aligned questions, microaveraged | 1 | 0 | 0 |
| One subject | 57 | 0 | 0 |
| One question | 13,002 | 533 | 113 |

The widest interval occurs on `moral_scenarios`, zero-based archive row 517. For the 1B, 2.8B and 6.9B offering, the three pair risks are 0.1021532193, 0.0899052489 and 0.1122231115. Selecting any of the three files incurs at least 0.1518623003 for a compatible teacher. On this prompt the worst of all 28 pairs is 0.1122231115 and the worst of all 246 eligible menus is 0.1518623003. Thus 0.13 illustrates the observed interval. The complete-test maximum over all menus equals its binary maximum of 0.0512034418. The natural sub-billion three-file offering exhibited no positive interval on any evaluation unit. The two smaller teacher cells, all menu-size counts, threshold comparisons and selected examples are in [the results](results.json). [Locally frozen design](PROTOCOL.md) · [Eight-row certificate and pinned source links](witness.json)

In a retrospective follow-up the public 12B checkpoint was the sole teacher. The seven other files were compared across every possible workload, either the 57 subjects or the 13,002 individual questions. Among all 99 menus of size three or larger, none admitted a positive threshold interval under either definition. The seven-file menu's minimax choice was 6.9B, with excess 0.0179200149 for subject workloads and 0.1963672752 for individual workloads. Both 0.0001 and the 0.0078 reference already failed on pairs. These experiments use a reproducible file-selection question constructed from the archived model evaluations. They establish no observed purchase or deployment decision. [Follow-up design](KNOWN-TEACHER.md) · [All 127 offerings and workload witnesses](known-teacher-results.json)

## Offline reproduction

Run these commands in this directory:

```console
python -I -S -B witness.py
python -B replay.py
```

The first command needs only the Python standard library. It checks the selected example directly from its 32 recorded scores at 60 decimal digits, enumerating all 28 pairs and all 246 eligible menus. The second requires NumPy and refuses network socket operations in its calculation processes. It recomputes the full analysis from the derived KL table, checks the counts by directed-difference enumeration, and compares 3,338 endpoints against a separate 50-digit computation originally made on the source scores. It writes temporary calculations in this directory and removes them on exit. [Source-score verification](verified.json) · [Independent count verification](count-check.json)

The compressed [derived KL table](losses.npz) occupies 5,577,327 bytes, SHA-256 `6359b7906a7cab92d75463aaef38ac0886b19da008dabb4858d1a960d0a17a74`. Its three non-pickled arrays are `loss` (13,002 × 8 × 8 binary64 values), `subject` and `row` (zero-based within-subject archive row). Entry `loss[i,t,a]` is the forward KL from teacher t to candidate a on question i after normalizing each model's recorded log likelihoods over the four letters. Both model axes follow [the same ascending size order](model-runs.json). The diagonal is zero. This representation permits averaging over other declared workloads and checking every cell or menu offline.

The eight model archives included 14,042 questions in the same order. On 1,040 questions at least one stored continuation contained additional tokens. Every retained row has the same full prompt and unpadded input-token prefix across four choices and eight models, and exact singleton continuation IDs 329, 378, 330 and 399. Of these retained rows, 373 had a common truncated input. The displayed example was untruncated. [Alignment by subject](alignment.json) · [Tokenizer provenance](letter-tokenizer.json)

## Reconstruction from the published evaluations

The full replay was tested with Python 3.10.10 and NumPy 2.2.6. The optional source reconstruction was tested with PyArrow 24.0.0 and Requests 2.32.3. Run the following commands with access to the upstream datasets.

```console
python -B fetch.py
python -B provenance.py
python -B align.py --verify-ledger
python -B verify.py
python -B extract_witness.py
```

`fetch.py` downloads 456 Parquet files (202,273,041 bytes) and verifies each SHA-256 against its pinned Hugging Face LFS entry. Readers who already hold the archive can run `python -B align.py --verify-ledger --raw-root PATH` offline. It rebuilds the directed KL from the original records, compares the loss array and identifiers byte-for-byte and checks the complete exclusion record. Omitting `--verify-ledger` rebuilds the derived ledger. The optional `verify.py` evaluates full KL again from these original scores using 50-digit decimal arithmetic. The eight run receipts identify each model checkpoint SHA, torch.float16, and the same LightEval revision `43cff840721bd0214adb4e29236a5e2ca1813937`. No model inference is needed. [File URLs and digests](inventory.json) · [Official run URLs, checkpoint and software revisions](model-runs.json)

## Source attribution and terms

The evaluation observations were published by the Hugging Face Open LLM Leaderboard for EleutherAI's Pythia models on MMLU by Hendrycks et al. This bundle contains independently calculated KL values, identifiers, and the 32 source measurements for the single numerical witness. The complete original score records, questions and prompts are available from their upstream publishers. The MMLU data card specifies MIT and the Pythia model card specifies Apache-2.0. In all eight pinned evaluation repositories the data card’s licensing section says “[More Information Needed]”. The repository metadata and file lists also supply no license. The analysis code in this repository is covered by its MIT license. [Evaluation repository metadata](archive-metadata.json) · [MMLU data card](https://huggingface.co/datasets/cais/mmlu) · [Pythia model card](https://huggingface.co/EleutherAI/pythia-70m-deduped) · [Historical evaluation dataset](https://huggingface.co/datasets/open-llm-leaderboard-old/details_EleutherAI__pythia-70m-deduped)
