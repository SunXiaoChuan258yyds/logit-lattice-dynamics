# How much does evaluating every released model tell an auditor about the next model?

This retrospective analysis uses the 480 top-512 rows and Qwen's 96-row native file from commit `18d1344`. The auditor first receives all exact loss differences between published files, then faces an unrestricted new pair. A separate calculation allows the writer to prepare supplementary bits for any later query within those five published Qwen files.

## Exact scores on a known catalogue and an unseen pair

For known tail mass \(M\), \(k\) tokens and cap \(c\), the smallest worst-case TV diameter after \(d\) exact real linear measurements equals \(\min\{M,kc-M,c\lfloor(k-d)/2\rfloor\}\). \(m\) files supply at most \(m-1\) independent loss differences. Coordinate tilts of a positive normalized reference attain the optimum. An unseen pair of bounded log-ratio oscillation \(B\) incurs worst regret \(B/2\) or \(B/4\) times this diameter, for deterministic or randomized choice. When \(2\lceil M/c\rceil\le k\), the least fixed directory that can detect *every* pair of disjoint tails with some uniformly positive margin has \(k-2\lceil M/c\rceil+2\) files. A fixed fraction of the unrestricted margin can require exponentially many files even on a specified subfamily of complementary tail pairs. [Proof of the exact diameter, detection threshold, conditioned bounds and binary graph](theory.md) · [Matching exponent at fixed relative margin](covering.md) · [Closest prior work](prior-work.md)

The following calculation conditions on the scores actually returned for each row. Give the auditor the original exact head probabilities and all within-catalogue loss differences, in addition to the paid top-512 bytes. A bound based on the tail's mass distribution yields an alternative law with the same exact observations. Fractions are computed separately for each row. All medians in this section use the lower middle order statistic. Decimal medians are rounded for display; the threshold counts use the unrounded endpoints in the row files. \(B=1\), \(\gamma=10^{-4}\) nat/position.

| Released family | Positions | Files | Lower median necessary file count to detect every disjoint pair | Lower median TV bound from actual teacher | Lower median fraction of tail mass | Rows exceeding \(\gamma\), unseen pair, deterministic / randomized |
|---|---:|---:|---:|---:|---:|---:|
| Pythia-160M | 192 | 4 | 47,976 | 0.0273243 | 67.69% | 183 / 183 |
| Granite-350M | 192 | 3 | 98,590 | 0.0054305 | 65.12% | 175 / 170 |
| Qwen-0.8B | 96 | 5 | 246,248 | 0.0069684 | 67.86% | 83 / 82 |

The vocabulary widths are 50,304, 100,352 and 248,320, respectively. The Pythia table uses the original full-width row including its padded vocabulary. The counts in the fourth column are conservative rowwise lower bounds from the integer head floors. They concern the existence of a discriminating pair of files for every disjoint pair of allowed teachers. The TV and risk columns instead condition on the actual released-file scores and exact teacher head. They give lower bounds from the sparsity and overlap of vertices of the conditional polytope. As a reference, all catalogue queries on this fiber have zero excess because their exact gaps were given away. The positive alternative may be chosen arbitrarily close to an extremal real-probability completion, preserving the observed head and all relative scores. Its realizability by a specific neural checkpoint or as FP32 logits has not been established. Rows are fixed positions in the published panels, with repeated articles and common checkpoints. These are finite-sample counts, not independent deployment trials.

A separate physical check reverses the multiset of FP32 tail logits below the head cutoff and leaves boundary ties fixed. Every such row has exactly the same leading IDs and probability floors because the head and the multiset of all logits are identical. The script checks the sorted multiset and the ordered head on both arrays for all 480 rows, authenticates each existing file, and runs the original certified writer on both arrays on position 0 of each of the three panels. For each resulting pair of numerical teachers, the following table compares the best material adversarial query on the actual directory with the unrestricted pair of oscillation one. The already released queries have their actual oscillations. Their scores are ordinary double-precision arithmetic. An individual permutation can change their exact scores.

| Panel | Positions | Finite catalogue, det. / random, excess \(>\gamma\) | Unseen pair with \(B=1\), det. / random, certified excess \(>\gamma\) |
|---|---:|---:|---:|
| Pythia | 192 | 93 / 93 | 183 / 183 |
| Granite | 192 | 22 / 21 | 175 / 174 |
| Qwen | 96 | 18 / 18 | 85 / 83 |

## Supplementary bits for Qwen's actual five-file catalogue

The readout is the paid native prefix of the *entire observed 96-row panel*. The future question may name any of the ten file pairs. The writer can use the actual teacher, the fixed files and catalogue identity when computing one deterministic supplemental message. The reader must achieve \(10^{-4}\) nat/position for every teacher with those bytes. A randomized reader pays expected excess. Alternative rows may vary independently across positions. New lower witnesses are checked against the pinned NumPy writer that produced this panel; the earlier two-header upper bound also covers its audited UCRT counterpart. A particular shared neural checkpoint need not produce the alternatives.

| Purchased depth | Necessary messages | Sufficient messages | Necessary–sufficient fixed-length bits |
|---|---:|---:|---:|
| 4 | 120 | 120 | 7 |
| 6 | 8 | 8 | 3 |
| 8 | 2 | 2 | 1 |
| 12 | 2 | 2 | 1 |
| 16 | 1 | 1 | 0 |

At four and six bits we regenerated all 20 archived pair-extremizing FP32 panels. For every proposed source row we compared both header floats and every paid code with the original file, verified the complete panel hash against the earlier orbit archive, and now scored it against all five files. With the original panel, the 21 jointly scored teachers have chromatic numbers 13 and 2, respectively, for both decision rules. The graph checker uses rational operations on outward score endpoints and confirms that the inferred edge sets from the upper and lower endpoints agree. It supplies a clique and coloring at both widths. A stronger four-bit lower bound uses one valid row per position drawn from this menu. We constructed 47 different complete orders with every adjacent gap greater than \(2\gamma\), making all 47 panels pairwise incompatible for both decision rules. Row choices and their conservative gap margins are saved; search failure for another order gives no upper bound. Thirteen further linear contrasts selected after this search generated 1,248 valid four-bit rows and raised the lower bound to 59 pairwise incompatible panels. Linear programming is used to propose choices. The lower bound is checked by exact rational sums of the explicit selected endpoints.

Changing the mass within the purchased code intervals realizes all \(5!=120\) catalogue orders at four bits. For each of 33 directions and all 96 rows, we held the original maximum as the value at one eligible token, filled the row's available exponentiated mass in decreasing contrast order, and re-encoded the resulting FP32 logits. Both header floats and every high code reproduced the paid bytes in all 3,168 trials. Each of the 120 saved assignments picks one admitted completion at each of the 96 positions. The smallest adjacent gap over all assignments is at least 0.0058618727 nat/position. Every two different orders disagree on some pair, for which mixing still costs more than \(\gamma\). Thus all 120 messages are necessary and sending the true order attains this bound. The assignments combine valid independent numerical rows under the original NumPy writer.

At six bits, 1,920 replacement trials matched all purchased bytes. They give eight distinct orders with smallest adjacent gap at least 0.0002508166. Two packet-only queries using the previously audited header bound certify Artemis minus Unsloth at most -0.0007784963 and Unsloth minus Rom at most -0.0038307987. Together with the previously proved precedences these leave exactly the eight achieved orders. The readout for each query costs 17,879,852 teacher bytes. [Five-depth message table](qwen-catalogue.json) · [Four-bit row selections](qwen-prefix-4-filled-orders.json) · [Six-bit row selections](qwen-prefix-6-filled-orders.json)

For the general upper bounds the reader uses the known physical outer intervals directly on pairs whose worst regret is already within tolerance. The writer transmits the true ordering only on the other queries. Enumerating total orders consistent with the certified strict precedences gives the stated numbers of patterns. At 8 and 12 bits the Rom/static witness pair conflicts even for a randomized decoder. At full width the two-header certificate covers static on that pair, while the other nine are already settled. All bounds in this table concern the known catalogue and the panel's readout plus one extra message. They do not count the offline cost of knowing and scoring the catalogue. [Original authenticated orbit records](../native/orbits/README.md) · [Twelve-bit witness and full-word upper certificate](../native/fullword/normalizer/README.md)

## Replay

From the checkout root, run the portable verifier with the repository's NumPy. It recomputes the exact rational small instances, checks 5,460 normalized teacher/file comparisons, aggregates the 480 positions, reconstructs graph colorings, verifies the explicit row assignments at 4 and 6 bits and counts the admissible order patterns.

~~~powershell
$work = 'research/prospective-audit/library-information'
python -B "$work/verify.py"
~~~

The source captures and original paid files live in the release input layout one level above the checkout. Running the following commands additionally regenerates and authenticates the published-file scores and FP32 alternatives. The original numerical writer used NumPy 2.2.6. No model forward pass is required.

~~~powershell
python -B "$work/replay.py" --raw-root ..
python -B "$work/physical.py" --raw-root ..
python -B "$work/extend.py" --raw-root ..
python -B "$work/filled.py" --raw-root .. --width 4
python -B "$work/filled.py" --raw-root .. --width 6
python -B "$work/six_bit.py" --raw-root ..
~~~

The joint scoring scripts require the original teachers only for the lower-bound construction. The six-bit upper reader opens the [public descriptor](six-bit-inputs.json), the requested pair of candidate arrays and exactly the authenticated paid prefix. Full native words and the teacher are outside this reader's inputs. The default check verifies all reported margins without SciPy. Recreating the search for row assignments uses SciPy 1.15.3 and NumPy 2.2.6 with `mixed.py --lp --write`, `extend.py --score --write`, and `filled.py --width 4 --write` or `--width 6 --write`. The saved assignments and proofs carry the lower bounds regardless of the optimization algorithm. The choices of these diagnostics were retrospective. [Mathematical review and version hashes](independent-check.md)
