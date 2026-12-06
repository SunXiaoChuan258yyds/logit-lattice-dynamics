# CPU reproduction audit before the checkpoint-trajectory reveal

We executed the normal reproduce.run entry point in a fresh output directory. A temporary audit wrapper stopped execution when it first reached trajectory_score.summarize. This deliberate stop kept the checkpoint trajectory outside this audit. The archived inputs and published forecasts were read-only throughout. The trajectory summary, its LaTeX, and the combined conference figure will need a separate check against the measured trajectory.

## Entry-point results

The Brown and Cornell tables, Reuters onset, all 42 transformer trajectory files, the legacy Pythia scores, and all conference comparisons before the trajectory stage agreed with their archived values. The legacy main PNG, main-data.csv and numbers.tex each matched the published file byte for byte.

| Conference check | Seconds | Comparison |
|---|---:|---|
| Phase probe errors and document intervals | 0.623 | Full coupled-probe scores.json matched |
| Shared linear head | 1.593 | Full shared scores.json matched |
| Batch-noise binary estimates, contextual estimates and collision identity | 0.083 | All entry-point summaries matched |
| Native GEMM | 0.733 | 414 means and interval endpoints matched to within 4.44e−16 |
| Fitted origins | 0.682 | 186 means and interval endpoints matched to within 3.55e−15 |

The complete timed path from the original tables through these checks took 9.702 seconds after Python imports on the audit machine. Python was 3.12.14, NumPy 2.5.3 and Matplotlib 3.11.2. BLAS and OpenMP each used one thread. The process imported neither PyTorch, Transformers nor SciPy. The archive-scoring path needed no model weights, network access, or GPU. The conference plot enumerates the eight registered steps in chronological order and the phase-probe checkpoints in 14m/70m order. Its numeric point and image comparisons are outside the timed path above.

## Independent checks outside the entry point

- Full GEMM and fitted-origin summary JSONs matched independent calls to their primary scorers in 1.109 and 0.594 seconds. This extends the entry-point aggregate checks to all numerical fields and decision gates.
- The optional noise document audit rebuilt the source-token matrices, exact two-sample population figures and sensitivity intervals from the pinned 20 Newsgroups archive and tokenizer in 10.827 seconds. It required tokenizers 0.21.4 and the local source archive and tokenizer file. It loaded no neural-network weights and imported no PyTorch. All additional fields of results/noise/independent-check.json matched.
- The independent shared-head calculation reproduced all four primary RMSE/oracle estimates and paired intervals and checked the finite matrix identities in 2.25 seconds including interpreter startup. The exact noise recurrence and tie tests passed in 0.83 seconds including startup.
- tests/center_math.py uses only the Python standard library. It enumerates finite error-box vertices, verifies the finite certificate with positive absolute roundoff allowance, tests moving origins in the uniform lower bound, probes the limiting coefficient, and checks binary nonuniqueness and the strict three-class counterexamples with tied and distinct logits. The file also exercises BF16 halfway and gradual-underflow cases and hard-label corrections of both signs. These finite checks accompany the analytic proof in the paper.

Run the theory checks with `python tests/center_math.py` and `python tests/noise_math.py`. Run the additional shared-head checks with `python experiments/shared_checks.py --measurements`. The full released entry point remains `python reproduce.py --output REBUILT`.
