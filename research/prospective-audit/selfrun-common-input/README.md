# Controlled post-cache deployments on common inputs

Print the core Markdown tables with **`python -B tables.py`** from this directory, or `python -B /path/to/selfrun-common-input/tables.py` from any directory. This standard-library command recomputes the controlled census, natural-text menus, fixed-schedule calibration, matched sparse guarantees, physical ambiguity counts, mixed-record comparisons, same-budget bitmap and native-header controls, the 336 prospective projection menus and the publisher QA decision table from the archived measurements. It writes to standard output. For fixed-choice bootstrap intervals, run `python -B recompute.py --bootstrap` here or `python -B natural/replay.py` for the natural texts (NumPy required). [Physical witnesses](census/qeval-certificate/WITNESSES.md) · [Mixed-record results](census/mixed-record/RESULTS.md) · [Compact IDs](census/mixed-record/bitmap/README.md) · [Paid normalization header](census/native-header-control/README.md) · [Held-out projection menus](heldout-layout/README.md) · [Bidirectional physical witnesses](census/mixed-record/record-order-witness/README.md)

Twelve fixed passages provide two causal rows each for SmolLM2-135M-Instruct and Qwen2.5-0.5B-Instruct. The initial draw produced one equal-size, three-file menu per model. The census includes those two menus in its 343 Smol and 125 Qwen menus. All frequencies below describe this finite generator on these passages. The two studies contribute zero independent publisher releases. [Initial registration](PREREG.md) · [Census registration](census/PROTOCOL.md)

The default target is 34 tables. From the repository root, `python -I -S -B -X utf8 verify_core_tables.py` checks the compact receipts and prints each table's number and SHA-256. Add `--tables` for Markdown, `--through 26`, `--through 28` `--through 30` or `--through 32` for an earlier set, or `--available` to retain the original numbers and identify missing receipts. The default verifies that all 34 are available. Tables 27–30 cover physical count-cache accuracy, bounded writer capacity, complete-file conversion costs and same-session timing. The ttindall costs use three documented executions under explicit scan assumptions. [Random count results](external-demand/native-sufficiency/random-workload/RESULTS.md) · [Capacity proof](external-demand/native-sufficiency/random-writer/random-lower/README.md) · [Complete archive protocol](external-demand/native-holdout/whole-archive/PROTOCOL.md) · [Timing protocol](external-demand/cross-evaluator/ephemeral/crossover/PROTOCOL.md).

Table 31 compares ordered token IDs, compressed categorical counts and stochastic rounding with a nearest fallback under identical byte caps. The three Qwen pooled MAEs follow the target/naive, target-B/bartowski and target-U/unsloth menus. Flash document counts reuse the same 128 writer realizations across ten documents. Table 32 reports strict decisions and decisions with excess below 0.0001 nat in each separately calibrated 95% family. Its final three rows use the same new 383-row archive and show outward-rounded interval endpoints. Each interval family fixes its future menus independently of the writer's coins. [Qwen hard caps](external-demand/native-sufficiency/sample-workload/multinomial/README.md) · [Flash hard caps](external-demand/flash-next/count-transfer/multinomial/README.md) · [Reader comparison](external-demand/native-sufficiency/count-confidence/CATEGORICAL.md) · [Fresh archive verification](external-demand/native-sufficiency/count-confidence/live/verification.json).

Table 33 rechecks the fixed six-file catalogue, its fifteen pair intervals and all 57 nontrivial post-read subsets. Separate constructed examples verify 255 native submenus and 225 parameter combinations in the storage bounds. Table 34 compares two sealed messages on one newly acquired October candidate, with the committed pre-reveal predictions, native scores and two zero-computation decision rules. The new message used independent coins after menu registration. A joint claim covering the reused message also assumes that menu selection was independent of its earlier coins. [Catalogue decisions](external-demand/native-sufficiency/count-confidence/live/catalogue/README.md) · [October registration](external-demand/native-sufficiency/count-confidence/live/october/PROTOCOL.md).

## Portable replay

From this directory, run the first command with Python 3.10 or later. It needs only the standard library and archived files. The second command includes the registered document bootstrap and checks the original Git objects, requiring NumPy and the indicated history. Supply a new filename for the optional ledger.

```powershell
python -B recompute.py
python -B recompute.py --verify-git --bootstrap --ledger controlled-actions.csv
```

The replay checks the six prediction-era file hashes, reselects every action from the frozen point scores and oriented pair bounds, and compares the action with its dense regret. The CSV gives each of the 7,332 actions, including both packet widths, all initial document and two-file submenus, free policies in the census, abstentions, next-token NLL and both regret endpoints. Use `status == error` to select material errors. The JSON report includes family-specific denominators, first certified widths, byte costs, simultaneous point errors and corrections. The registered boundary is mean forward-KL excess of 0.0001 nat per position. A gap within 0.00000001 of that boundary, or an outward interval crossing it, is indeterminate. All recorded decisions resolve.

The 77,559-byte [dense row statistics](records/dense-rows.jsonl) store the 24 rows, in frozen row order, for each of 36 candidates. The columns give KL, observed next-token NLL and the lower and upper dense KL bounds. Six additional records store the original row-wise directed pair enclosures for the initial draws. The SHA-256 is `6dab86d32911abe96b2c5e44a893e0e9551295e6ab79220d49068a1bb8769fe7`. The first line binds both original dense-source hashes and both prediction commits. The [menu receipt](records/menus.json) identifies the overlap, and the [packet lock](records/packet-lock.json) binds the teacher and row hashes. The reader uses the frozen family forecasts in [initial records](records/) and [census records](census/records/).

## What the replay recovers

| 8-bit outcome | Smol | Qwen |
|---|---:|---:|
| Initial direct / midpoint anchor | both abstain | both release middle |
| Initial separate | abstains | abstains |
| Initial document menus, adequate direct / anchor / separate | 10 / 10 / 0 of 12 | 10 / 10 / 0 of 12 |
| Native 4-bit / 8-bit cumulative bytes for 24 rows | 590,544 / 1,180,368 | 1,823,952 / 3,647,184 |
| Matched qeval 4-bit / 8-bit bytes for 24 rows | 590,448 / 1,180,272 | 1,823,952 / 3,646,992 |
| Census denominator | 343 | 125 |
| Adequate free choices, always early / middle / late | 102 / 46 / 195 | 115 / 10 / 0 |
| Best of the three family-wide free policies | 195/343, late | 115/125, early |
| Uniform lottery, material actions / total actions | 686/1,029 | 250/375 |
| Adequate native midpoint / matched qeval | 343 / 341 | 125 / 125 |
| Direct and anchor, adequate / abstained / material | both 277 / 66 / 0 | both 96 / 29 / 0 |
| Separate, adequate / abstained / material | 0 / 343 / 0 | 0 / 125 / 0 |
| Both point readers materially wrong / valid direct corrections of both | 0 / 0 | 0 / 0 |
| Informed bytes / strictly correct decoded menus | 8 / 343 | 5 / 125 |

The primary prediction required an earlier direct certificate on **both** initial menus. It failed on Smol. Every initial 4-bit full-panel certificate abstained. At 8 bits the midpoint chose the dense winner on both menus. Smol qeval chose middle instead of late, costing 0.000105641805 nat per position. Exactly two census menus have a material 8-bit point error, both from Smol qeval choosing block 13 over block 24. The early alternatives are blocks 4 and 5. The first of these is the original draw. Every census certificate issued for the first time at 8 bits. The informed payloads, `060075ca6cb5ce5b` and `032cfccf34`, decode to the unique winner on every legal menu. Each winner's upper dense KL bound is strictly below every rival's lower bound. [Informed writer, cost and codebook](census/MENU-CODE.md)

## Four-bit choices and pairwise errors

Run `python -B recompute.py --width-comparison` for the matched four-to-eight-bit transitions, identities and multiplicities of point-reader errors, and the signed-gap analysis. These are exploratory decompositions of the frozen forecast and dense measurements. The census registered its primary accuracy comparisons at the 8-bit ceiling.

Each table cell below gives **strict winners / material errors / distinct (wrong pick, true winner) pairs** at the 4-bit budget. The free rules select their stratum at either width. Each menu contributes once within its family.

| Family | Menus | Native midpoint | Matched qeval | Always early | Always middle | Always late |
|---|---:|---:|---:|---:|---:|---:|
| Smol | 343 | 300 / 43 / 14 | 341 / 2 / 1 | 102 / 241 / 47 | 46 / 297 / 65 | 195 / 148 / 29 |
| Qwen | 125 | 108 / 17 / 4 | 125 / 0 / 0 | 115 / 10 / 2 | 10 / 115 / 23 | 0 / 125 / 30 |

At 8 bits the native midpoint repaired all 43 and 17 material errors, respectively, and chose the strict winner in every menu. Direct certification and its midpoint anchor each released 15 of those 43 Smol choices and zero of the 17 Qwen choices. Matched qeval retained its same two Smol mistakes at both budgets. Both four-bit point readers failed on those two menus, and both eight-bit certificates abstained on them. The counts reuse the same 36 files and two sets of teacher rows.

For every pair of files from distinct strata, subtract their mean packet scores in the same order as their mean dense KL values. The absolute gap error is the absolute difference of those two contrasts, in nats per position. All 222 dense contrasts have a strict sign by their outward enclosures. All three point readers produced strict estimates. The following medians and maxima include every pair, including pairs whose endpoints both lose to a third candidate.

| Family | Reader and teacher budget | Reversed signs / pairs | Median absolute gap error | Maximum absolute gap error | Min–max absolute true gap among reversals |
|---|---|---:|---:|---:|---:|
| Smol | Native midpoint, 4-bit | 16/147 | 0.004020520 | 0.012847443 | 0.000062563–0.009046635 |
| Smol | Native midpoint, 8-bit | 0/147 | 0.000242212 | 0.000653033 | — |
| Smol | Matched qeval, 4-bit budget | 1/147 | 0.000202309 | 0.000859643 | 0.000105642–0.000105642 |
| Qwen | Native midpoint, 4-bit | 7/75 | 0.004729266 | 0.012791948 | 0.001385403–0.008139077 |
| Qwen | Native midpoint, 8-bit | 0/75 | 0.000595114 | 0.001813643 | — |
| Qwen | Matched qeval, 4-bit budget | 0/75 | 0.000025845 | 0.000066933 | — |

## Original chronology and full reconstruction

The Git order is historical local evidence. The registration `9c65b46` precedes the teacher packet seal `062f194`, the first random recipe draw `a55ddf6`, the census registration `e71aea5`, the two initial forecasts `e9105ae` and the 468 census forecasts `459b89d`. Both initial forecast hashes already existed at census registration. The investigator disclosed receipt of their identities without inspecting ranks or dense outcomes. The original two menus could be opened after their own lock and were included as previously opened overlap for the census. [Census disclosure](census/disclosure.json)

To verify the **retained original captures**, set `$work` to the directory containing `dense.json`, `census/dense.json`, the two teacher directories and the per-family census directories. The first command checks both source hashes, extracts all statistics, and compares the recovered actions, counts and bootstrap intervals to the original dense outputs. The second hashes both teachers and all 36 distinct candidate NPY files and re-evaluates KL and NLL by a separate centered-logit calculation. On the archived arrays, the maximum absolute discrepancy was 2.78e-15 for 504 Smol rows and 5.28e-15 for 360 Qwen rows. Every recomputed KL lay inside its original dense interval. This verification reused recorded outward intervals. The heavyweight dense-audit commands below regenerate them.

```powershell
python -B recompute.py --extract $work --stats "$work/recovered-rows.jsonl" --bootstrap
python -B recompute.py --verify-arrays $work
```

To **rebuild the physical files from weights**, use a separate local clone containing the original locks. Run from this study directory. Place the pinned Windows llama.cpp b13032 DLLs and quantizer in `native-cache/bin` beside the clone, the scalar writer's source at `native-cache/upstream-perplexity.cpp`, the qeval implementation at `prospective-corpus/qeval-source.py`, and the two F16 references at `publisher-transfer/weights/{smol135,qwen05}-teacher.gguf` in that same parent directory. The [weight inventory](../publisher-transfer/inputs.json), [preflight digests](../publisher-transfer/preflight.json), [packet provenance](records/smol135/packets.json) and [runtime instructions](../publisher-transfer/README.md) identify the original dependencies. Set `$qpy` to the pinned CPU PyTorch/NumPy Python executable and `$zig` to Zig 0.13.0. The numerical writer checks Windows UCRT locally.

```powershell
$work = Join-Path ([IO.Path]::GetTempPath()) ("controlled-rebuild-" + [guid]::NewGuid())
New-Item -ItemType Directory $work | Out-Null
$families = @("smol135","qwen05")
$registration = "9c65b46781712bfe4af0b2029d38adb0aa533103"
$initialLock = "e9105ae61c84ff3e64cabda57f84889653f444da"
foreach ($f in $families) {
    python -B capture.py teacher $f --registration $registration --work $work
    & $qpy -B readers.py pack --family $f --work $work --zig $zig
}
python -B seal_packets.py --work $work --out "$work/packet-lock-repeat.json"
python -B menus.py build --menu-lock records/menu-lock.json --receipt "$work/menus.json" --work $work
foreach ($f in $families) {
    python -B capture.py candidates $f --registration $registration --work $work --candidate-sources "$work/$f-candidate-sources.json"
    & $qpy -B readers.py blind --family $f --work $work
    if ((Get-FileHash "$work/$f/forecast.json").Hash -ne (Get-FileHash "records/$f-forecast.json").Hash) {
        throw "$f initial forecast differs"
    }
    python -B census/capture_census.py $f --work $work
}
python -B census/check_weights.py --work $work --output "$work/weight-audit.json"
```

`menus.py build` replays the recorded seed. The historical `menus.py draw` sampled once after the teacher packet seal. The initial six GGUFs remain under `$work/weights`. The census builds each additional four-block variant with `census/quantize.py`, verifies its named tensors, captures its logits and releases the temporary GGUF. The six overlapping captures are hard-linked. The original CPU forwards and quantization were not repeated during the compact recheck above.

To **lock freshly regenerated census forecasts** in that disposable clone, first retain the original files as copies under `$work`. The frozen reader writes new family forecasts into its records directory and rejects a conflicting existing file. Fresh capture timings change the manifest SHA. Preserve that fresh SHA when locking the replay. The original forecasts and original result hashes remain available from the two historical Git objects.

```powershell
foreach ($f in $families) {
    Move-Item -LiteralPath "census/records/$f-forecast.json" -Destination "$work/$f-original-census-forecast.json"
    & $qpy -B census/forecast_census.py $f --work $work --workers 4
}
git add -- census/records/smol135-forecast.json census/records/qwen05-forecast.json
git commit --allow-empty -m "Lock fresh controlled census forecasts before dense reconstruction"
$repeatLock = git rev-parse HEAD
python -B dense_audit.py --work $work --prediction-commit $initialLock --output "$work/dense.json"
python -B census/audit.py --work $work --prediction-commit $repeatLock --out "$work/census/dense.json"
New-Item -ItemType Directory "$work/rebuilt-code" | Out-Null
python -B census/informed_writer.py --work $work --out "$work/rebuilt-code" --prediction-commit $repeatLock
foreach ($f in $families) {
    if ((Get-FileHash "$work/rebuilt-code/$f-informed.bin").Hash -ne (Get-FileHash "census/records/$f-informed.bin").Hash) {
        throw "$f informed payload differs"
    }
}
```

The heavy replay produces per-row dense values and outward intervals, both dense audit JSON files and the two physical informed messages. Receipt timestamps and manifest hashes associated with a new capture belong to that run. The portable extraction above is bound to the source hashes of the original run.
