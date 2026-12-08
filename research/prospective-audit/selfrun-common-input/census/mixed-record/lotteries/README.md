# Randomized file choice from frozen directed bounds

Optimizing a lottery added **zero certified menus** at the registered tolerance of \(10^{-4}\) nat per position. Coverage was unchanged in all 4,944 physical menu/reader observations and 1,040 separately labeled exact-head oracle observations. These counts reuse menus and documents across formats. Lottery bounds did decrease. In particular, all 37 designed menus still open under high-budget sparse AVX2 had a strictly smaller bound after optimization. Their smallest optimized bound was \(0.0001228359082\). All 17 designed abstentions of high-budget mixed AVX2 also had strictly smaller bounds. Their smallest was \(0.0003170115391\). [Protocol](PROTOCOL.md) · [Results and input hashes](results.json)

## The decision being randomized

An action \(a\) is one file. Before knowing which compatible teacher generated the fixed record, choose probabilities \(\pi_a\) and draw one action independently of that teacher. For a compatible teacher \(p\), let \(C_a(p)\) be its average forward KL to file \(a\). The expected regret is \(\sum_a\pi_a C_a(p)-\min_b C_b(p)\). A guarantee on this expectation allows an individual draw to exceed the tolerance.

Let \(\mathcal P\) be the set of compatible vectors of normalized row probabilities. Write \(\langle p,d\rangle\) for the row-average dot product, \(d_{ab}=z^b-z^a\), and \(c_{ab}\) for the row-average difference of candidate log partitions \(\ln Z_a-\ln Z_b\). Thus \(C_a(p)-C_b(p)=c_{ab}+\langle p,d_{ab}\rangle\). With \(h_{\mathcal P}(d)=\sup_{p\in\mathcal P}\langle p,d\rangle\), the exact record-specific value is
\[
  \min_{\pi\in\Delta_3}\ \max_b
  \left\{\sum_a\pi_a c_{ab}
     + h_{\mathcal P}\!\left(\sum_a\pi_a d_{ab}\right)\right\}.
\]
For each proposed lottery the worst teacher and the worst rival are both maximized over, so their order can be exchanged. All terms inside a single support evaluation use the **same teacher**. In a relative-weight box, that means the same vector \(w\) and denominator \(\sum_i w_i\) within each row. An outer approximation to \(\mathcal P\) gives an upper bound. Moving the lottery minimization inside the maximization over teachers would allow the decision to depend on the hidden teacher.

From archived upper bounds \(U_{ab}\ge\sup_{p\in\mathcal P}(C_a-C_b)\), set \(U_{aa}=0\) exactly. The readily computable upper bound is the finite-game value
\[
 v_U=\min_{\pi\in\Delta_3}\max_b\sum_a\pi_a U_{ab}.
\]
Each fixed choice is feasible in this minimization, hence \(v_U\le \min_a\max_b U_{ab}\). The physical worst-case value is bounded above by \(v_U\). A dual certificate for \(v_U\) proves optimality for the *matrix game*. A physical lower bound requires compatible teachers.

The difference between the two objectives can be strict even when all pairwise bounds are exact. Consider three worlds with respective regret vectors \(e_1,e_2,e_3\). Each world's best regret is zero. The exact worst regret of the uniform lottery is \(1/3\), which is optimal since \(\max_i\pi_i\ge1/3\). Here \(U_{ab}=1\) for \(a\ne b\), giving the matrix value \(\min_\pi(1-\min_i\pi_i)=2/3\). This finite example isolates the role of the shared world.

The minimax formulation and the finite matrix-game LP are established results. The repository already gives both a many-file lottery bound over compatible loss vectors and randomized lower bounds from priors on same-byte worlds. The calculation here applies the named three-file menus' archived directional bounds and evaluates their actual coverage at the frozen prices. It does not optimize the full shared-teacher support function. [Earlier many-file analysis](../../../../directory-feedback/appendix.tex) · [Earlier physical witness analysis](../../qeval-certificate/WITNESSES.md)

## Physical results

Every entry below is both the deterministic and the optimized-lottery coverage count. The units are 468 designed menus, four full natural panels, 48 natural documents, two full QA panels and 96 QA titles. Eight-bit mixed uses one physical mixed record at that budget. AVX2 results retain the previously stated numerical kernel contract.

| Physical reader | Budget | Designed /468 | Natural panels /4 | Natural documents /48 | QA panels /2 | QA titles /96 |
|---|---:|---:|---:|---:|---:|---:|
| Native | 4 | 0 | 0 | 2 | 1 | 39 |
| Sparse, common offset | 4 | 161 | 1 | 30 | 1 | 59 |
| Sparse, AVX2 | 4 | 349 | 3 | 42 | 2 | 79 |
| Native | 8 | 373 | 2 | 40 | 2 | 93 |
| Sparse, common offset | 8 | 330 | 3 | 42 | 2 | 74 |
| Sparse, AVX2 | 8 | 431 | 3 | 47 | 2 | 88 |
| Mixed, common offset | 8 | 437 | 3 | 48 | 2 | 92 |
| Mixed, AVX2 | 8 | 451 | 3 | 48 | 2 | 92 |

The ideal sparse oracle likewise had unchanged counts. At the lower and higher widths respectively these were 366 and 439 of 468 designed menus, three and three of four full natural panels, and 42 and 47 of 48 natural documents. No corresponding exact-head QA forecast was archived.

For every optimized lottery, the replay also checked that an outward dense-reference upper bound on its expected regret was at most the certified matrix value. Among issued lotteries, the largest point estimate of actual expected regret was \(0.00004249949\) on the designed menus and \(0.00005075755\) on the natural documents; the issued full natural panels and QA observations had point estimate zero. The rule issued no lottery in the designed four-bit native setting. These comparisons describe the observed teachers. Zero additional releases with the pairwise relaxation leaves open what a tighter shared-teacher calculation could establish.

## Four physical lower bounds

The previously verified eight Smol135 teacher worlds reproduce all twelve SCQ4 documents byte for byte in each world. They are compatible with the same packet and the candidates are fixed, so all eight can be evaluated on each of the four menus. For each world \(s\) and candidate \(a\) we reconstructed an outward interval \([L_{as},H_{as}]\) for the exact average cross entropy. The matrix
\[
  G_{as}=\max\{0,\ L_{as}-\min_b H_{bs}\}
\]
bounds each world's realized regret from below. The exact \(\min_\pi\max_s\sum_a\pi_aG_{as}\) lower-bounds the robust expected regret. A single rational distribution on the eight compatible worlds certifies each lower bound. Cross entropies suffice because the teacher-entropy term cancels within each world. The original directional construction allowed arbitrary finite-FP32 teacher logits, with no constraint that the same trained weights generate the alternatives. [World identities and complete re-emissions](../../qeval-certificate/witness-positive-replay.json) · [Bounded world scores](postlock.json)

| Designed SCQ4 menu | Earlier lower bound | Eight-world lower bound | AVX2 upper bound | Common-offset upper bound |
|---|---:|---:|---:|---:|
| 04 / 12 / 24 | 0.0003881599 | 0.0005143133 | 0.003508733 | 0.016453337 |
| 04 / 13 / 25 | 0.0004393182 | 0.0004773537 | 0.003579543 | 0.016691617 |
| 05 / 12 / 24 | 0.0003676433 | 0.0005143133 | 0.003508907 | 0.016602942 |
| 05 / 13 / 25 | 0.0003989043 | 0.0004773537 | 0.003772877 | 0.016789487 |

Displayed lower bounds round down and upper bounds round up. Each lower bound exceeds \(0.0001\). The additional worlds' off-diagonal regrets sharpen the numerical impossibility margins without changing the count of four. Full rational lower/upper matrix values and the supporting priors are in the result file. [Exact witnesses](results.json)

## Computation and replay

The LP has three variables after eliminating one probability: two free probability coordinates and an epigraph height. The checker enumerates pure strategies, edge intersections where two column payoffs tie, and interior intersections where three tie. These include a minimizer because the simplex is compact and the objective is the maximum of finitely many affine functions. Integer cross-products and common denominators evaluate each vertex exactly. For every reported optimum the checker verifies a feasible rational lottery, a feasible rational adversarial prior, the exact minimax equality, and every column inequality; then it compares the exact value to \(1/10000\). For eight physical worlds the dual has an optimum supported on at most three worlds, as there are three pure actions. The checker searches these supports and verifies all constraints. The closest value to the threshold across all evaluated settings is still over \(2.19\times10^{-5}\) away.

The protocol was recorded before the lottery solves, after the deterministic history was known, with SHA-256 `eb08f820b7ccd27112886b95462ef7a4712a764cfd7bb0ec70c6e8b0da6143ec`. QA reference files were opened under the joint prediction seal `1eb95aef504300402142de7ff2e220501d665296`. For census and natural panels, the reference uses the existing dense archives and their outward intervals. The portable post-lock file supplies QA title-level bounds and the cost intervals for the eight verified worlds.

From this directory, `python -B run.py` recomputes all 5,984 games using only the standard library. Add `--ledger NEW.jsonl` for every exact lottery, prior, bound, and observed regret. The reproducible ledger SHA-256 is `5596efd8d9f1ff6e562980a61b0735a9d199166f37ccce8173f64ca0b8e341cd`. With the original capture workspace, `python -B references.py` independently reconstructs the QA and physical-witness references and checks the saved file. [Exact game solver](game.py) · [Menu replay](run.py) · [Post-lock reference builder](references.py)

