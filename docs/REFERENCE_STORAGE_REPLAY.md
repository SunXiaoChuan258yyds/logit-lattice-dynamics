# Reproducing the complete Qwen reference-storage comparison

This study uses the ten WikiText-2 windows shared by the XeStrata and turboderp EXL3 3.05-bpw captures. The protocol was fixed after the full dense scalar reports and 640 of the 20,480 sparse-score rows were known. Its scope is the finite set of captured outputs. Each candidate is an observed inference path; the two labels do not establish equality of checkpoint byte counts or of runtime. [Frozen protocol](REFERENCE_STORAGE_PROTOCOL.md) · [Archive, rights and alignment](RANK_TRANSFER_USE.md)

## Stream and verify

The stream command fetches the small pinned manifests and publisher reports when starting from a new checkout and reuses them when present. The already published 640-row table in Git supplies the numerical overlap check. The earlier 1.91 GB sample cache need not be downloaded separately. The external archive is publicly accessible under the terms linked from its dataset card.

```powershell
python experiments/reference_stream.py --workers 8
python experiments/reference_storage_design.py
python experiments/reference_storage_verify.py
python tests/reference_storage.py
```

To check the archived results without the large transfer, run only `reference_storage_verify.py`. It compares the thirty full-file SHA receipts with the pinned 10 KB publisher manifest stored with the results, checks the range coordinates, recomputes the population means and analytic gap RMSEs with Python's standard library, and verifies the simulated choices against the saved draw arrays. This check on the released files works offline. The original Windows x64 stack used CPython 3.10.10 and NumPy 2.2.6. The `--strict-fp32` option requires the auxiliary per-candidate FP32 means to match bit for bit. The default permits a one-ULP difference only in those eight auxiliary means; the linear population estimands and design calculations use their separate checks.

Pass `--hub https://hf-mirror.com` to a fetch/stream command if needed. The streamed panel itself requires 62,119,731,200 source bytes, of which 1,092,608,000 are the two 55-position prefixes for each of the ten cases. Every byte contributes to the published SHA-256 of its source. The scorer drops those prefixes, slices to the first 248,077 vocabulary coordinates and normalizes each model on that universe. It checks both candidates' dense scores against the publisher's per-position numbers and the three overlapping K values against our earlier partial study. A finite source-byte hash verifies the capture file; the experiment does not regenerate EXL3 inference. [Source file manifest](https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits/blob/5294aa9ab94b0956742fc4c6528c21c1c3c08e42/manifest.json)

The streaming command issues at most eight simultaneous range requests by default. Each successful response must be HTTP 206 with the requested byte interval and the correct total object length. It writes a SHA-256 receipt for each range and a numeric score table per case. The raw response bytes are discarded after scoring. `build/qwen-storage-stream/progress.json` reports each completed batch; `failures.jsonl` records transfer exceptions when present. Fully verified cases are reusable after interruption. A partial case can be replayed to reconstruct its sequential whole-file hashes. The earlier 240 small range files have their own directory and are not removed by the streaming command.

The sparse reader uses the upstream head selection, BF16 rounding, tail guard and per-candidate clipping. The program also reports a float32 mean for each candidate to reproduce the precision of the public final reduction. Its storage estimator uses the linear, float64 mean of the clipped per-position differences. This distinction matters for a design-unbiased estimate. Platform-specific top-K tie selection, transcendental kernels and reduction order can still differ from MLX. The separate llama.cpp replay uses the row-relative uint16 quantizer, the reader's strict −16 cutoff and a double sum. [Pinned scoring rules](RANK_TRANSFER_USE.md)

For a separate score-only timing, `python experiments/reference_stream.py --time-old-sample` runs the six readers over the previously saved 640 rows after checking all 240 original range hashes. With NumPy 2.2.6 on the study machine it took 45.23 seconds of timed wall time and 43.34 seconds of process CPU time, scoring four rows per batch. Source access and result-table writing are excluded from this timing; the full stream ran concurrently. No candidate forward pass was performed locally. The public archive does not provide paired per-candidate capture times for these exact windows.

## Storage allocation and estimands

One dense record costs 992,308 bytes plus four bytes for its position. At the fixed budget of 127,015,424 bytes, 127 dense records fit, with 991,800 bytes left. A K=512 record uses 3,076 bytes, so all 20,480 sparse rows plus 64 additional indexed dense rows cost 126,504,448 bytes. K=1032 is the largest uniform public-format K that fits at every position, costing 126,894,080 bytes. Each sparse record includes the four-byte floor specified by the protocol. Full sparse coverage uses a shared, ordered inventory, so no additional per-position index is charged. The charged byte counts cover teacher information. The ledger records the number of candidate output rows evaluated per checkpoint. A deployment that recomputes them must also process the input prefixes leading to the selected positions; the row counts alone do not predict inference time.

For a hybrid estimate, compute the all-position clipped K=512 **pair gap**, then add the mean of dense-minus-cached pair gaps from the selected audit rows, weighted equally across the ten windows. The full dense mean is available to the experiment for evaluation. Applying the estimator requires only the selected dense records and the full sparse cache. The reported analytic design variance uses all residuals to assess the estimator on the known finite population. It is not free uncertainty information for a new deployed candidate. The individual and contiguous alternatives use the same selected records for both candidate endpoints, making the pair estimate a paired difference.

Dense-only uses 13 records in each of the first seven windows and 12 in the other three. The hybrid uses seven records in the first four and six in the other six. For contiguous eight-position blocks the dense-only comparator uses 15 blocks. Eight hybrid audit blocks cannot cover all ten windows. The specified dense-only fallback draws eight complete blocks uniformly from all 2,560 blocks and charges the acquired dense records. A supplementary hybrid uses the identical eight draws with the full sparse cache as its baseline. In each case the reader pays for four index bytes per stored dense row. Deterministic full-cache estimators are evaluated by their absolute population bias. Choice frequencies for randomized designs use 10,000 simulated selections; those draws are repeated allocations on one fixed benchmark.

The three columns in each stored draw are the estimates for A (XeStrata), B (turboderp) and the paired gap A−B. The random-number generator is PCG64 with seed 20261208. Each window contributes its population weight, including when its integer allocation differs by one record. For strata with $H_h$ reporting units and $n_h$ selected units, the exact design variance is the sum of $W_h^2(1-n_h/H_h)S_h^2/n_h$ over strata, where $S_h^2$ is the finite-population variance of the relevant individual score, block mean or audit residual with divisor $H_h-1$. These variances describe repeated selection of reference rows for the same fixed candidate outputs.

## Exhaustive measurements

Every scoring rule selected turboderp on the 20,480 recorded positions. The positive dense gap is 0.002787750 nats per token. All four earlier difference-estimator intervals for proxy gaps contained their subsequently measured population values. K=1032 was introduced by the new budget and had no prior interval. For the four public-format proxies, computing each candidate's final average in float32 changed the reported gap by at most 9.1 × 10⁻⁹ relative to the linear mean of the row differences. [Population means and earlier estimates](../results/reference-storage/population.csv) · [Per-window measurements](../results/reference-storage/case-means.csv)

| Rule | Complete-population gap A−B | Bias versus dense |
|---|---:|---:|
| Dense FP64 | 0.002787749934 | 0 |
| llama.cpp uint16 replay | 0.002789009874 | +0.000001259940 |
| Public K=512 | 0.002794226887 | +0.000006476953 |
| Public K=1032 | 0.002792532993 | +0.000004783059 |
| Public K=8192 | 0.002788960028 | +0.000001210095 |
| Public K=32768 | 0.002787777653 | +0.000000027719 |

At the 127,015,424-byte cap, adding 64 sampled dense audits to an all-position K=512 cache reduced exact design RMSE by **89.21 times** relative to sampling 127 dense rows alone. Correct choices increased from 6,033 to 10,000 out of 10,000 draws, a gain of 39.67 percentage points. These clear both frozen thresholds. The corresponding Monte Carlo Wilson intervals for the two finite-design choice frequencies are [59.37%, 61.28%] and [99.96%, 100%]. For the deterministic all-position K=1032 competitor, the forecast also held: it selected the same winner and had an absolute gap error of only 0.000004783. Its error was about 27.8 times smaller than the mixed estimator's RMSE on this particular inventory. Complete K=512 coverage alone also gave lower absolute error than the mixed estimator and required 62,996,480 bytes. The mixed estimator's guarantee concerns its design expectation; proximity of the deterministic proxy to the target here is an empirical property of this candidate pair. [Design results](../results/reference-storage/budget-designs.csv) · [Budget ledger](../results/reference-storage/budget-ledger.csv) · [Forecast checks](../results/reference-storage/budget-audit.json)

| Design | Charged bytes | Analytic gap RMSE | Correct selections |
|---|---:|---:|---:|
| 127 individual dense rows | 126,023,624 | 0.011875826 | 6,033/10,000 |
| All K=512 plus 64 individual dense audits | 126,504,448 | 0.000133119 | 10,000/10,000 |
| 15 window-stratified dense blocks | 119,077,440 | 0.016819845 | 6,145/10,000 |
| Eight dense blocks sampled over all windows | 63,507,968 | 0.021910701 | 5,682/10,000 |
| All K=512 plus the same eight audit blocks, supplementary | 126,504,448 | 0.000170486 | 10,000/10,000 |
| All K=512, deterministic | 62,996,480 | 0.000006477 | B |
| All K=1032, deterministic | 126,894,080 | 0.000004783 | B |

The 1,920 accepted range receipts cover all thirty upstream files continuously. Every source SHA-256 matched the publisher. The maximum discrepancy over the 40,960 separate dense losses was 1.78 × 10⁻¹⁵. All 3,840 overlapping individual sparse scores matched the earlier 640-row study exactly. The reader process ran for 55 minutes 19.7 seconds, including transfer, hashing and scoring. Its first 204,615,680 bytes had already been prefetched before the process clock started. One read timeout was retried, and the reported verified 62,119,731,200 payload bytes exclude network overhead and incomplete attempts. Peak process working set was 503,701,504 bytes. The new raw disk spool peaked at 204,615,680 bytes. The release retains zero new raw logit blocks and includes all six families of per-position scores. [Full-file verification](../results/reference-storage/source-verification.json) · [Independent result checks](../results/reference-storage/verification.json) · [Resource use](../results/reference-storage/run-cost.json)
