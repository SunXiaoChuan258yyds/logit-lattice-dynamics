# Which small shared-head changes can reverse the RFC decision?

The seven overlapping ddd/dug menus admit a same-byte reversal with a shared output update of Frobenius norm **14.677**, smaller than the **18.793** difference between the original BF16 matrix and the common Q4_0 output matrix of the nine real candidates. The eighth menu admits a same-byte reversal at **22.520**. The two fitted heads use different directions. At the logit level the conclusion changes: throughout the same-record region, every perturbation whose rowwise logit oscillations stay within the largest observed value of **2.408** preserves the authentic winner in **8/8** menus under the pinned AVX2 contract. The fitted heads concentrate weight changes on the measured contexts and have much larger oscillations. [Protocol](PROTOCOL.md) · [Physical witnesses](verified.json) · [Trust-region bounds](trust.json)

| RFC test | ddd to dug, 7 menus | ugd to udg, 1 menu |
|---|---:|---:|
| Fitted residual Frobenius norm | 14.67659 | 22.51975 |
| Previous extreme-target residual norm | 313.16273 | 314.20832 |
| Freshly emitted complete pure files identical to the original | 6/6 | 6/6 |
| Certified alternative winner lead, nat/position, rounded down | 0.00013813 | 0.00020058 |
| RFC logit-change RMS | 1.47126 | 2.33599 |
| Largest RFC logit-change oscillation | 15.31530 | 18.00784 |
| RFC mean next-token total variation | 0.00730 | 0.00898 |
| Off-fit mean total variation, 12 Python positions | 0.06684 | 0.07925 |

Both fitted heads changed zero top-1 tokens on the twelve RFC and twelve off-fit positions. Both changed all six off-fit pure records. Each alternative leaves the other menu group's authentic winner in place. All nine candidate distributions come from the old physical GGUF forwards on the identical token inputs. Fitting requires the measured states, candidates and already known extreme targets; extrapolation evidence is confined to six other documents. The source was a native tied BF16 output and the modified head was a shared untied, binary64 residual evaluated after the native projection, with final FP32 logits. The native trunk, text inputs and candidates stayed fixed. [Earlier rank-12 result](../shared-head/README.md) · [All selected rows, off-fit measurements and loss intervals](verified.json)

## The perturbation scales

The three released GGUF Q6_K outputs each had Frobenius distance 3.887–3.902 from the reference matrix and induced logit RMS 0.0495–0.0498 on the twelve frozen states. Their maximum per-row oscillations were between 0.461 and 0.482. The actual Q4_0 output had RMS 0.22081 and maximum oscillation 2.40752. We regenerated its original baseline GGUF byte-for-byte and checked its output tensor against each of the nine original candidate fingerprints. Output slots and native decoder types are in the receipts; the identical vocabulary and observed token orders of all three released models were already authenticated by the publisher-transfer preflight. Each quantized output matrix was applied using its real GGML kernel on the original states. These are output-only swaps; whole-checkpoint changes also alter the hidden states. Each swap changed every measured pure file and preserved the authentic winner on all eight menus in its own forward. [Decoded matrices and kernel scales](scale.json) · [Observed files and all actual winner intervals](swap-controls.json)

For z′ with the same pure bytes as z, let r bound maxⱼ(z′ⱼ−zⱼ)−minⱼ(z′ⱼ−zⱼ) on every measured row. The conditional tail probabilities are the native probabilities tilted by factors whose largest-to-smallest ratio is at most exp(r). Maximizing the signed candidate contrast over these factors and incorporating the observed head and normalizer gives the certified radii below. The native dense reference is an input to this stability audit. The table covers every shared output perturbation meeting the effective budget, including changes the finite fitting search never tried. [Proof and numerical checks](theory.md)

| Certified radius, rounded down | Seven menus | Eighth menu |
|---|---:|---:|
| Strict source winner, logit oscillation | 2.51979 | 3.17841 |
| Source action within 0.0001, logit oscillation | 2.56169 | 3.22268 |
| Strict source winner, generic matrix Frobenius sufficient radius | 0.01874 | 0.02363 |

At the actual individual Q4_0 oscillations, the directed upper bounds on source winner minus runner-up are −0.00096278 and −0.00236350 nat per position. Each Q6_K profile also certifies both groups. Larger radii can escape these sufficient bounds without supplying a reversal. The small generic matrix radii use only hidden norms and Cauchy–Schwarz, whereas the observed input-dependent oscillations distinguish the Q4_0 swap from a smaller but targeted matrix. [All competitor bounds and both tolerances](trust.json)

## One extra word before the candidates

A candidate-independent FP32 word storing an outward upper on Σ_{j outside the paid set}pⱼ² adds four bytes per row (48 bytes for this panel). The original pure files alone certified 0/8 on either recorded contract. The added word certifies the eighth menu under AVX2, with a lower lead of 0.00110224. For the seven other menus the certified upper excess of ddd over dug is 0.00014453, just outside 0.0001. Under the common-offset contract the augmented reader certifies 0/8. These are outcomes for the stated certified reader. The statistic can be priced in a different wire layout only after accounting for that layout's available bits. [Writer, dual bound and reader](tail_moment.py) · [Twelve exact words and eight menu outcomes](moment.json)

## Search and replay

All fourteen original uniform-fraction blended panels kept the pure bytes and none yielded a tolerance reversal. Some rows never bracketed the required peak log-probability within the registered ±0.002 shift. A separately frozen follow-up permitted bounded shifts with a strict per-token cap. Two shifted panels crossed strict order in the ddd/dug group; one crossed 0.0001. The fixed-fraction grids and all failures are preserved. A finite gain-versus-squared-change search over accepted per-row alternatives inspected 76 and 75 distinct panels respectively, including fixed-fraction choices. Each selected panel was then fitted as one shared matrix and executed in a new native model pass. Its output agreed with the intended FP32 panel bit-for-bit, and the original production writer independently regenerated the complete six-file record. These are attained upper bounds on the minimum required weight change. [First search](blend.json.gz) · [Capped-search protocol](CAPPED-PROTOCOL.md) · [Capped trials](capped-blend.json.gz) · [Finite panel roster](selection.json.gz)

Run the following from the repository root in the original local forward-study layout. The external directory `../shared-stability-raw` contains the regenerated Q4_0 baseline, fitted weights, raw outputs, full files and diagnostics. Native inference and Torch writer execution use separate processes. The checks recompute both matrix norms by the row Gram equations, enumerate 256 tilt vertices and 420 feasible moment-grid comparisons, independently enclose the twelve moment words, and verify the signed risk bounds at radii 2.5197 and 3.1783 using another source-softmax enclosure. [Independent receipts](check.json)

```powershell
$p = "research/prospective-audit/selfrun-common-input/shared-stability"
$py = "../qeval-env/Scripts/python.exe"
& $py -B "$p/scale.py"
& $py -B "$p/blend.py"
& $py -B "$p/blend.py" --capped
& $py -B "$p/blend_selection.py"
& $py -B "$p/verify_heads.py" --forward
& $py -B "$p/verify_heads.py"
& $py -B "$p/trust.py"
& $py -B "$p/moment_trial.py"
& $py -B "$p/swap_controls.py"
& $py -B "$p/check.py"
```
