# Four external quantization-release decisions on LAMBADA

The cheap qeval top-128 reader selected the strict dense-KL winner in **all four primary 96-document decisions**. All four choices were certified at eight bits, with zero material corrections or abstentions at the registered tolerance of 0.0001 nat per next-token distribution. Across the 32 secondary twelve-document windows, qeval made one material error. The progressive reader corrected that choice at twelve bits and stayed within budget. The full-word point estimate also chose the dense winner in that window. [Registered policy](PROTOCOL.md) · [Packet predictions](predictions.json) · [Dense outcomes](results.json)

A post-hoc fixed choice of i1 also wins every primary task and all 32 windows, at zero teacher bytes. This rule provides no all-compatible-teacher certificate. The posterior check with the paid top-128 IDs reconstructs the only window reversal using the conditional KL of the merged tail. The same script measures each paired log-ratio oscillation from float64 differences of the original candidate logits. With the restored source data and pinned PyTorch environment, run `python -B tail-check.py --work <raw-directory> --qeval-source <pinned-qeval-source>`. [Post-reveal decomposition](tail-check.json) · [Physical replay](tail-check.py)

## What the four decisions represent

The paired files are the static and importance-weighted (i1) releases from the same distributor for the same upstream base and the same named four-bit K-block preset. The released llama.cpp table provides Q4_K_S and Q4_K_M, with Q4_K as an alias for Q4_K_M. Two previously unevaluated model families and the complete two-preset frame yield four deployment decisions. Every pair had different named tensor payloads. The 82 publisher file records include ten selected GGUFs. All ten downloaded successfully and ran on the b13032 CPU backend. Ten transient range-request failures were retried. [Publisher inventory and source hashes](inputs.json) · [Whole-file and input audit](preflight.json)

| Primary decision | Static / i1 model bytes | Static / i1 dense mean KL | Selected | First certificate | Progressive teacher bytes | Progressive / direct wall s |
|---|---:|---:|---|---:|---:|---:|
| H2O Danube3 500M, Q4_K_S | 304,631,072 / 304,631,328 | .078752 / .049073 | i1 | 8 bits | 3,220,652 | 8.930 / 8.289 |
| H2O Danube3 500M, Q4_K_M | 317,877,536 / 317,877,792 | .064466 / .044283 | i1 | 8 bits | 3,220,652 | 1.970 / 1.277 |
| AllenAI OLMo 1B, Q4_K_S | 696,558,496 / 696,558,720 | .053959 / .034861 | i1 | 8 bits | 4,977,836 | 2.477 / 1.722 |
| AllenAI OLMo 1B, Q4_K_M | 733,520,800 / 733,521,024 | .045207 / .027705 | i1 | 8 bits | 4,977,836 | 1.881 / 1.310 |

Each primary decision uses the same 96 systematic positions across the 5,153-example English default LAMBADA test file. Each example retains the entire context before its last word. The four decisions share the texts and the two presets within a family share a teacher. Eight prespecified disjoint windows per decision give repeated measurements within this fixed list. These four primary results and 32 window results have separate denominators. They give descriptive counts for these two families. The official tokenizer and native output dimensions agree at 32,000 for Danube. OLMo's 50,304-output model has 50,280 lexical IDs and 24 unused output positions. The KL calculation and all certificates retain its full native axis. All 96 completions aligned within both families. [Dataset and evaluation-task revision](inputs.json) · [Native and upstream vocabulary sizes](source-vocabulary.json)

## The corrected window and observed last-word outcomes

In Danube Q4_K_M window 6, qeval assigned .04487729 to static and .04628443 to i1. Dense KL gave .05695918 to static and .05409385 to i1. The default's excess was **.00286533**, or 28.65 times the tolerance. The twelve-bit certificate for i1 minus static was [−.00348036, −.00228248]. The release rule switched to i1, with zero true regret. Its teacher traffic was 594,620 bytes, against the 786,620-byte direct budget. Wall time was .175 s versus .126 s for direct certification. Both the maximum-only progressive baseline and the direct full-word point score also selected i1. [Window forecasts](predictions.json) · [Actual window scores and labels](results.json)

The observed-word result ran in the opposite direction in that window. Static answered 9/12 words correctly with mean word NLL 1.84946, and i1 answered 7/12 with NLL 2.14118. The reference answered 7/12. Thus the certified correction improved fidelity to the full teacher distribution at the scored boundary. It did not improve the observed-word metrics there. Across all 96 examples, accuracy is the fraction for which every token of the gold word was the greedy prediction under teacher forcing. Word NLL sums the target token losses before averaging over words. The complete receipts also give token-normalized NLL, word perplexity and the F16 reference's own diagnostics. [Per-model and per-window label diagnostics](results.json)

| 96-document decision | Static / i1 exact word hits | Static / i1 mean word NLL |
|---|---:|---:|
| Danube Q4_K_S | 50 / 50 | 2.351337 / 2.324320 |
| Danube Q4_K_M | 54 / 54 | 2.302968 / 2.372390 |
| OLMo Q4_K_S | 53 / 53 | 2.049782 / 2.039125 |
| OLMo Q4_K_M | 54 / 58 | 2.034017 / 1.990955 |

All 32 windows initially withheld a recommendation at four bits. The correct qeval choice was withheld in 31 windows and the one material qeval error was corrected. Eleven windows first certified at six bits, 19 at eight bits and two at twelve bits. All 32 final actions achieved zero dense regret. The strong full-word point baseline made zero material errors. The primary policy's optional second-header computation was never required before release because the maximum-only bound sufficed at its stopping width. The separate full-code sensitivity experiment applied both headers to every row and preset and encountered zero unsupported rows. [Forecasts and stopping decisions](predictions.json) · [Full-code sensitivity forecasts](sensitivity-predictions.json)

## Byte budget and elapsed time

The advance budget for each query was the qeval packet plus one full native 16-bit packet. Native decoding, interval computation, candidate verification and the common qeval work are charged to every comparator that uses them. The first task includes a cold Torch import. These elapsed CPU-host observations are single runs with shared filesystem caches. The contingency would purchase a real original FP32 NPY, compute dense scores and check the winning action independently. No query required that extra purchase. [Timing and producer receipts](costs.json) · [Per-decision budget ledger](results.json)

| Query group | qeval only, bytes / s | Stock-style 16-bit point, bytes / s | Maximum-only progressive, bytes / s | Primary progressive, bytes / s | Direct certified, bytes / s |
|---|---:|---:|---:|---:|---:|
| Four primary decisions | 591,360 / 9.556 | 31,607,984 / 2.994 | 16,396,976 / 15.053 | 16,396,976 / 15.258 | 32,199,344 / 12.598 |
| 32 secondary windows | 591,360 / 2.537 | 31,609,216 / 2.552 | 15,396,736 / 7.343 | 15,396,736 / 7.383 | 32,200,576 / 5.678 |

The primary progressive rule saved 49.08% of teacher bytes over four whole-sample queries and 52.18% over 32 window queries. Direct certification completed faster in both groups. Task-wise totals count independent query purchases. At production time each family generated its common reference packets only once for each scope. The ten GGUFs occupy 7,488,492,416 bytes. Exactly 960 successful model/document forwards consumed 77,445 input tokens and 1,028.26 accumulated model wall seconds. Core scalar encoding took 2.61 s, native packet emission .91 s and qeval packet production 9.79 s. The stock-style point reader is the archived NumPy replay of the b13032 truncated operations. Every native packet was produced with the source-compiled pinned C++ scalar b13032 writer, UCRT exponential/logarithm, checked rounding mode and logarithm dispatch. [Source binding, exact bytes and stage timings](costs.json)

## Deletion sensitivity

The signed gap below is i1 minus static in nat per document boundary. Every one of the 96 leave-one-document and eight leave-one-window gaps for every primary decision was strictly below −0.0001. The sealed full-code predictions already certified all those signs and tolerance comparisons. The dense results include the signed contribution and independent interval for every document, the retained sample size and the exact set of excluded source row IDs. These are fixed deletion diagnostics. [Before-reveal specification](SENSITIVITY.md) · [Before-reveal intervals](sensitivity-predictions.json) · [Dense deletion tables](sensitivity-results.json)

| Decision | Dense range after deleting one document | Dense range after deleting one window |
|---|---:|---:|
| Danube Q4_K_S | [−.0310512, −.0276880] | [−.0319344, −.0269442] |
| Danube Q4_K_M | [−.0213956, −.0162211] | [−.0226561, −.0141419] |
| OLMo Q4_K_S | [−.0211596, −.0168195] | [−.0211789, −.0161371] |
| OLMo Q4_K_M | [−.0181569, −.0163478] | [−.0185188, −.0154249] |

## Reproduction and release chronology

The original registration is commit `148bb64d8194e48ccd5ab53d8656bc1483b105bb`. The two equivalent deletion orientations were recorded at `95f1384177b98f412add47d05652e25843595a83` and `34e149c7f6474beca894455dacb11505d20ba6dc`. Commit `999a53ef1bd701223d8bf7026f2fbc755ce16163` sealed the policy and deletion predictions before dense scoring or label evaluation. Their file SHA-256 values are `eef040ae8318fca9187ecc7dbd78e9ce2c9f2216b24b3d3e93072561f038c9f9` and `f1be212d206228d485440831f7e6e6e382eebfaf9c7f60818dbf80c34fd5ff97`. [Policy numerical lock](predictions.json) · [Deletion numerical lock](sensitivity-predictions.json)

From a clean checkout, the following command independently recomputes both denominators, the actions, budget totals, directed containment and all deletion classifications. It uses only the Python standard library and the small committed records.

```powershell
python -I -B research/prospective-audit/external-tasks/verify.py
```

Add `--raw PATH/TO/external-tasks` to hash all 1,084 released source and replay files against their 7,851,820,833-byte index. The literary source file and complete reversible context token sequences stay at the dataset source and in local production storage. The public inventory contains the exact source revision and content hashes. To regenerate the full numerical evidence, acquire the text and binaries listed in the inventory and use the matching b13032 CPU and qeval environments. Set `$zig` to the archived Zig 0.13.0 executable. Use a fresh working/output copy for a new run because elapsed times, and consequently forecast-file digests, change with hardware. [Raw file index](raw-index.json) · [Pinned inventory](inputs.json) · [Source-compiled writer and capture](capture.py)

```powershell
python -B inventory.py --work $work
python -B fetch.py --work $work
python -B capture.py audit --work $work
python -B capture.py capture --work $work
& $qevalPython -B capture.py pack --work $work --zig $zig
& $qevalPython -B reader.py --work $work
python -B sensitivity.py packets --work $work
python -B reveal.py --work $work --prediction-sha256 $publishedPolicyDigest
python -B sensitivity.py truth --work $work --sensitivity-sha256 $publishedSensitivityDigest
python -B account.py --work $work
python -I -B verify.py --raw $work
```

