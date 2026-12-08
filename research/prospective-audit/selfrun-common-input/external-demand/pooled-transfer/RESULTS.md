# One file for 32 previously unvisited WikiText blocks

The first panel fixed Unsloth as a single-file choice before this sample. The October public ranking chose Bartowski. The new panel's mean native KLD difference, Bartowski minus Unsloth, was -0.012356190 nat. Under the registered ±0.0001 margin this is a material reversal. The file with lowest mean among all three was October Bartowski Q4_K_M.

The paired finite-population standard error was 0.009106523 nat and the approximate 95% t interval was [-0.030929066, +0.006216687] using 31 degrees of freedom. The full interval did not clear +0.0001 nat. The median block contrast was -0.002692953. Leave-one-block-out means ranged from -0.013365710 to -0.002896362. The endpoints of these textual contrasts were block 288 (-0.305610844) and block 1 (+0.018938937).

Unsloth beat Bartowski by more than 0.0001 nat on 7/32 blocks and lost by more than that margin on 24/32. Inverting both hypergeometric tails gives 35–138 of the 354 eligible blocks for the material-benefit count (9.89%–38.98%). The mean interval is a survey approximation and remains sensitive to influential blocks. Each observation is one 32-position target inside a nonoverlapping 768-token window.

| Fixed file | Panel mean native KLD | Regret vs best single file | Block wins | Mean block-local regret | Worst block-local regret |
|---|---:|---:|---:|---:|---:|
| October Bartowski Q4_K_M | 0.023960707 | 0.000000000 | 25 | 0.001236521 | 0.018938937 |
| Unsloth Q4_K_M | 0.036316896 | 0.012356190 | 7 | 0.013592711 | 0.305610844 |
| mradermacher i1-Q4_K_M | 0.036347117 | 0.012386411 | 0 | 0.013622932 | 0.104574539 |

| Prespecified contrast estimate | Predicted, nat | Absolute error, nat |
|---|---:|---:|
| frozen_count | +0.000321311 | 0.012677501 |
| zero | +0.000000000 | 0.012356190 |
| published_quantdiff | -0.004961000 | 0.007395190 |

| Block | Bartowski minus Unsloth, nat | Lowest-KLD file | Leave-one-out mean, nat |
|---:|---:|---|---:|
| 16 | -0.002599730 | October Bartowski Q4_K_M | -0.012670914 |
| 356 | -0.004890914 | October Bartowski Q4_K_M | -0.012597005 |
| 125 | -0.007835810 | October Bartowski Q4_K_M | -0.012502008 |
| 43 | -0.006315820 | October Bartowski Q4_K_M | -0.012551040 |
| 256 | -0.023234263 | October Bartowski Q4_K_M | -0.012005284 |
| 372 | -0.003386927 | October Bartowski Q4_K_M | -0.012645521 |
| 206 | -0.016804624 | October Bartowski Q4_K_M | -0.012212692 |
| 135 | +0.000803197 | Unsloth Q4_K_M | -0.012780686 |
| 217 | +0.000795365 | Unsloth Q4_K_M | -0.012780433 |
| 288 | -0.305610844 | October Bartowski Q4_K_M | -0.002896362 |
| 84 | -0.003194390 | October Bartowski Q4_K_M | -0.012651732 |
| 287 | -0.000010895 | October Bartowski Q4_K_M | -0.012754425 |
| 346 | -0.000151813 | October Bartowski Q4_K_M | -0.012749879 |
| 232 | -0.008241635 | October Bartowski Q4_K_M | -0.012488917 |
| 236 | -0.003805689 | October Bartowski Q4_K_M | -0.012632012 |
| 280 | -0.000302769 | October Bartowski Q4_K_M | -0.012745010 |
| 174 | +0.009316199 | Unsloth Q4_K_M | -0.013055299 |
| 101 | -0.001277342 | October Bartowski Q4_K_M | -0.012713572 |
| 226 | -0.011536351 | October Bartowski Q4_K_M | -0.012382636 |
| 201 | -0.001324866 | October Bartowski Q4_K_M | -0.012712039 |
| 377 | +0.002918910 | Unsloth Q4_K_M | -0.012848935 |
| 20 | -0.002786177 | October Bartowski Q4_K_M | -0.012664900 |
| 1 | +0.018938937 | Unsloth Q4_K_M | -0.013365710 |
| 196 | +0.001212394 | Unsloth Q4_K_M | -0.012793886 |
| 126 | -0.005751687 | October Bartowski Q4_K_M | -0.012569238 |
| 27 | -0.002333209 | October Bartowski Q4_K_M | -0.012679512 |
| 74 | -0.004539312 | October Bartowski Q4_K_M | -0.012608347 |
| 307 | -0.012796486 | October Bartowski Q4_K_M | -0.012341986 |
| 197 | -0.003187845 | October Bartowski Q4_K_M | -0.012651943 |
| 166 | -0.001804188 | October Bartowski Q4_K_M | -0.012696577 |
| 117 | -0.001243154 | October Bartowski Q4_K_M | -0.012714675 |
| 366 | +0.005583669 | Unsloth Q4_K_M | -0.012934895 |

## Acquisitions and computation

The complete 256 selected ranges delivered 508,567,552 native bytes. The local lossless segments occupy 54,862,101 bytes. The transfer ledger records 15 failed requests and 0 separately observed failed-response bytes. Acquisition took 594.6 wall seconds and 242.1 process CPU seconds. The historical token header and all three existing weights were reused.

The CPU-only b13032 run used at most four model threads and below-normal process priority. It executed 96 new 768-token forwards, totaling 2325.6 wall seconds and 8730.7 process CPU seconds for decoding. Native scoring, native range reconstruction and row hashing took 20.7 wall seconds. The three prior-block calibration forwards took another 76.4 wall seconds. Each reproduced all 32 earlier candidate-vector hashes and native KLD values using its original output mask. An independent sparse native scorer checked all twelve fields on one new row per block/model, totaling 1,152 scalar bit comparisons. The 3,072 new full-vocabulary row hashes and twelve native fields are in the signed per-candidate ledgers. Dense output persisted on disk was zero bytes.

The initial panel and its local model winners were known when this follow-up was posed. The one-file choices and competing estimates were fixed at d891ed1. The new simple-random sample and frozen coordinate frame were committed at ff6b8d7 before source range access. The reference comes from one public corpus. These replayed comparisons involve no observed external purchase.

Run `python -I -S pooled_results.py` against the tracked compact receipts to reconstruct every displayed selection and survey estimate. The public source, fixed weight identifiers and sampled ranges appear in sample.json and source.json. The local lossless native range files are independently fingerprinted there.
