# Data, access and computation

All outcomes are in natural-log units per predicted token. The unit is a normalized character in the two character experiments, a vocabulary word (including the OOV class) on Reuters, and an original Pythia next-token target on the frozen checkpoint. Do not pool these effects. Please cite the originating corpora and model when reusing measurements.

| Input | Selection and original access | What this project distributes |
|---|---|---|
| Brown and Cornell movie reviews v2.0 | Official NLTK data packages; hashes in `experiments/table.py` and `experiments/transformer.py`. Brown tags are removed at the last slash. Hash-based document partitions and preprocessing are specific to each prespecified test. [Brown metadata](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/brown.xml), [movie review metadata](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/movie_reviews.xml), [Cornell](https://www.cs.cornell.edu/people/pabo/movie-review-data/) | Document names, count tables, states or aggregated scores. Text is acquired separately. Brown has noncommercial restrictions. |
| Reuters-21578, NLTK distribution | Original training/test directories in the hash-pinned archive. Train 256 documents, calibrate on 128 additional training documents, test on 160 official test documents. Select IDs by hash among eligible lengths. [Original archive](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/reuters.zip) | Identities of sampled documents, per-document loss summaries, forecasts. No articles or words from documents are packaged. |
| Pythia-14m | EleutherAI final checkpoint, fixed revision `cf967c0a9a04383db6f7b1108d86b2962634b4ac`. See the [official model](https://huggingface.co/EleutherAI/pythia-14m/tree/cf967c0a9a04383db6f7b1108d86b2962634b4ac) and [registered procedure](CHECKPOINT_PREREG.md) for the 20 Newsgroups and inaugural-address documents. | Only per-document aggregates, hashes and frozen predictions. Acquire model and third-party corpora from their sources under the originators’ terms. |

## Finite-precision and native-head revision

The [input inventory](RESEARCH_INPUTS.json) records all fixed upstream paths and SHA-256 values. This Git repository carries numerical observations. The separate noncommercial research handoff includes the redistributable original inputs and directions for the others. [Handoff and offline setup](HANDOFF.md)

| Records | What can be regenerated |
|---|---|
| [Finite-origin panel](../results/finite-center/rows.csv.gz) | Recompute the aggregate box certificates on CPU from 384 rows of stored endpoints. For new row endpoints or directed-interval checks, either use the two full-vocabulary EWT arrays in the numerical-cache attachment or extract them from the pinned checkpoints. [Handoff](HANDOFF.md) |
| [Target-law sensitivity](../results/decision-radius/rows.csv) | Run `python experiments/decision_radius.py` to reconstruct both contamination thresholds and the conditional-KL primal/dual bracket. Add `--row-cache DIRECTORY --folder OUTPUT --write` to recompute witnesses from the full logits. |
| [OPT-125m](../results/transfer/README.md) and [Pythia-1B](../results/transfer-1b/README.md) | Each folder documents exact model revisions, GPU setup and three-stage commands. The separate CPU check scores nine forecasts, reuses 4,000 document-bootstrap draws and reconstructs the reported paired comparisons from held-out token data. |

## Conference revision

The English Web Treebank sample uses the official Universal Dependencies English EWT release r2.15. The scalar probe experiment uses test-partition documents; the separate longitudinal study selects disjoint calibration and evaluation documents from the train partition. Both use original next subword tokens. Newsgroup panels keep document identities paired across output operations and models. None of these document samples are independent model training seeds. [English EWT release](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.15) · [20 Newsgroups](http://qwone.com/~jason/20Newsgroups/) · [Pythia-70m](https://huggingface.co/EleutherAI/pythia-70m) · [DistilGPT2 fixed revision](https://huggingface.co/distilbert/distilgpt2/tree/2290a62682d06624634c1f46a6ad5be0f47f38aa)

| Frozen or measured quantity | Execution and evidence |
|---|---|
| Scalar probes, fixed checkpoint inference and transfer to natural vocabulary rows | [Protocol including phase budgets and scoring](COUPLING_PREREG.md), [row extraction](../experiments/probe_rows.py), [forecast and reveal entry points](../experiments/probe_experiment.py), [numerical lock](../forecasts/coupling), [per-row outputs](../results/coupling) |
| Paired perturbation of a shared readout | [Model, selection, lock and exact rerun commands](SHARED_RESULTS.md), [archived paths](../results/shared) |
| Finite-batch target and phase noise | [Preregistered and secondary analyses, corpus and commands](NOISE_RESULTS.md), [raw batches and trial means](../results/noise) |
| CUDA native output multiplication | [Hardware, commands, per-token decomposition and profiler record](../results/gemm/README.md) |
| Calibration of a deployable head on two architectures | [Parameter and test locks, CUDA setup, commands and raw token data](../results/origin/README.md) |
| Terminal BF16 across eight saved pretraining states | [Split, primary estimands and interval rules](TRAJECTORY_PREREG.md), [official checkpoint retrieval](../experiments/trajectory_fetch.py), [model execution](../experiments/trajectory.py), [score reconstruction](../experiments/trajectory_score.py) |

The ordinary CPU reconstruction uses archived numerical inputs. The checkpoint sweeps involved model inference from authenticated-by-digest public weights, while the small training trajectories and randomized readouts were measured under the interventions described in their protocols. Recovering the original public pretraining optimizer states or replaying Pythia pretraining is outside the experiment.

## Recomputing or retraining

With Python 3.10+ and packages in `requirements.txt`, run `python reproduce.py` at the repository root. This reads the frozen artifacts and writes tables, the main figure and the paper’s numerical TeX cells under `reproduced/`. It checks the paper cells against the released copy. Training is optional. For new raw training runs use a separate checkout or an empty output location; archived runs are guarded against overwriting. The original gradient and phase settings, randomized units and hold-out procedure for each experiment are in the files named `*_PREREG.md`.

~~~sh
python tests/theory_check.py
python experiments/transformer.py self-test
python experiments/transformer.py run --device cuda --corpora-dir PATH_TO_BOTH_ZIPS --out build/new-transformer
python experiments/verify_transformer.py results/transformer
python experiments/checkpoint.py --help
~~~

To rerun the character-table and Reuters training from the released source in a separate copy, first move that copy's old `results/table` and `results/onset` directories to an unused destination. Leave the sealed forecasts intact, then run:

~~~sh
python experiments/table.py train brown --cache PATH_TO_BOTH_ZIPS
python experiments/table.py train movie_reviews --cache PATH_TO_BOTH_ZIPS
python experiments/onset.py reveal --archive PATH_TO_REUTERS_ZIP
~~~

For a coefficient-only rerun of the character forecasts and the word-model forecasts, use another empty copy of `forecasts` (retain one reference copy elsewhere). Use `table.py forecast` instead of `table.py train` and `onset.py predict` instead of `onset.py reveal`. The public baseline and confirmation commits retain the archival originals. Follow the checkpoint CLI stages in order when regenerating FP32 and then measuring rounding.

The main Transformer run used Windows, Python 3.12.14, PyTorch 2.14.0+cu126, NumPy 2.5.3 and a single RTX 4060 Laptop GPU with 8 GB. Six initializations times seven conditions used 4,128,768 training-target exposures; the run with intermediate scoring took 314 seconds and peaked at about 80 MB of allocated PyTorch tensors (driver-level GPU usage is larger). The character-table runs used NumPy on CPU and took about 10 seconds per corpus. See individual runtime and provenance files for their configurations. The article builds from the `paper/` directory with `latexmk -pdf main.tex` after numerical reproduction. The Chinese one-page summary builds there with `xelatex decision-zh.tex`.

The MIT license covers project-authored code and documentation. It does not relicense third-party corpora, weights or papers. Some links are provided for personal retrieval in accordance with their own terms. The PDF is a discussion draft without claimed authorship or a submission declaration.
