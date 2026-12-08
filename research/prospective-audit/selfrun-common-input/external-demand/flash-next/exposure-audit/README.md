# Historical exposure of the 40 Flash-Next positions

All 40 positions, all ten WikiText windows, the teacher, and both EXL3 candidate outputs had already been evaluated together. The 20,480-row local table contains the exact 80 dense binary64 values subsequently recorded on the 40 positions. The two publisher reports had already disclosed every position score. The December 8 commits establish an order of local steps for the new reader experiment. They cannot establish that these underlying data or dense outcomes were unknown.

## Objects, dates and matched positions

The public revision is `5294aa9ab94b0956742fc4c6528c21c1c3c08e42`. The last commit for both official result files at this revision is October 24, 2026 at 14:44:45 UTC. Each file names 10 cases and includes 2,048 indexed KL values per case. Together the two files already determined every selected dense winner at zero evaluation cost. A fresh offline join of the two reports against the historical full table verified all 40,960 entries, with maximum absolute differences of 1.11×10⁻¹⁵ for turboderp and 1.78×10⁻¹⁵ for XeStrata. [Pinned publisher tree](https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits/tree/5294aa9ab94b0956742fc4c6528c21c1c3c08e42/results) · [Report revision and Git blobs](publisher-tree.json) · [Full checks](publisher-check.json)

On December 7 at 01:24:47 UTC+8, commit `4f5088acaa7748fcbbe9a9f7a3befcb1d1e812e4` recorded the 640-position panel and the separate 160-position panel from the same windows. The range receipt for the latter links to protocol `188e983da66acf72b9ba4a3ede800749153d0e79`. The archived 160-position grouped-tail analysis reuses these same keys. The 640-position packet archive reuses the first panel. On December 7 at 01:42:16 UTC+8, commit `9830f90dc6efff1546349f0f52cff7159be760f5` recorded all 20,480 positions, three streams of raw source checks, and dense, portable llama.cpp, and four uniform-tail head scores for each candidate. Its protocol was `e584245fb99b59bf5387ef62441e00ed802639cb`. The Chinese manuscript at `0493819fb9be3dea0761a16cbb9a5d0afa5dc66f` documented the population means of 0.15866331 and 0.15587556 and the reversal on 160 positions. The registered 40-row frame and teacher-only prediction commits are dated December 8 at 16:48:45 and 16:55:05 UTC+8, respectively. [Frame](../frame.json) · [All Git blob IDs, SHA-256s and joins](exposure.json)

Candidate letters changed between studies. The old A is XeStrata and the old B is turboderp. Here A is turboderp and B is XeStrata. The equality check joins on whole-object SHA-256, case and scored index. For teacher and XeStrata the physical FP32 row is the scored index plus 55. For turboderp it is the scored index. All arrays have 248,320 columns and dense comparison uses the same 248,077 valid IDs. The row manifest maps each of the 120 present ranges to a covering hashed range among the 1,920 older physical ranges. It also gives the ten teacher, ten turboderp and ten XeStrata whole-object SHA-256s. [Row and object manifest](exposure.json)

| Window | Four previously scored indices |
|---|---|
| wiki2_r0 | 243, 888, 925, 1026 |
| wiki2_r1 | 244, 392, 1208, 1485 |
| wiki2_r2 | 324, 359, 391, 883 |
| wiki2_r3 | 660, 777, 1612, 2030 |
| wiki2_r4 | 305, 478, 624, 1185 |
| wiki2_r5 | 240, 299, 1058, 1705 |
| wiki2_r6 | 383, 672, 1073, 1780 |
| wiki2_r7 | 674, 721, 813, 1020 |
| wiki2_r8 | 252, 852, 1225, 1295 |
| wiki2_r9 | 484, 699, 731, 1828 |

For a separate historical Qwen checkpoint, the December 7 chronological-release study had used the same ten full input token-ID arrays at eight positions each. Its teacher and candidates differ. Comparing token IDs and absolute physical indices, including the 55-position prefix, gives 0/40 overlapping indices. These are additional instances of prior text exposure only. [Chronological study](../../../../chronological-release/README.md)

## Sensitivity to removing historical positions

The signed quantity is mean KL(turboderp) minus mean KL(XeStrata), in nats per scored position.

| Positions | Count | Signed dense difference | Lower KL |
|---|---:|---:|---|
| Original full population | 20,480 | −0.002787749934 | turboderp |
| Earlier panel | 640 | −0.003242418294 | turboderp |
| Earlier disjoint panel | 160 | +0.004236128000 | XeStrata |
| Current registered sample | 40 | +0.009211079325 | XeStrata |
| Current sample after excluding the 640 and 160 | 40 | +0.009211079325 | XeStrata |
| Current sample after excluding all previously evaluated positions | 0 | undefined | undefined |

The selected sets overlap in all ten documents. Only their positions differ between the three small panels. Removing prior exposure at document, candidate-pair or full-population position level leaves no holdout. An independent generalization estimate cannot be computed. The original registered 40-position result is retained. [Offline sensitivity](exposure.json)

## What the later implementations measured

The forty-row check also compares the scores produced by different programs. The old portable NumPy llama.cpp implementation and the newly compiled scorer differed by at most 5.53×10⁻⁸ nats across 80 values and picked the same candidate at each of the 40 positions. The old K=512 reader rounded the teacher head log-probabilities to BF16 and spread the remaining teacher mass uniformly across omitted coordinates. The later StillDeadcode transfer used its stored probability representation and treated the tail as one category. The maximum difference between those 80 scores was 0.164550368 nats, with identical strict winners on 40/40 positions. The preexisting full table retains scalar scores for both candidates. The later paid-reader bounds, measured service timings and twelve-field native parity checks are evidence about these implementations on reused inputs. The four-point/full-population direction reversal illustrates an effect already documented on the 160-position panel. [Earlier scoring implementation](../../../../../../experiments/reference_stream.py) · [Physical reader and scorer transfer](../scorer-transfer/README.md)

## The old ZIP

The original 66,720,794,070-byte ZIP has recorded SHA-256 `635f0b4196077985ed4475f8a7e1e00e54682f51fb66230ff2488b34c18bd954`. The original filename was retired after a recorded verification of the reconstructed original digest. This audit opens its 66,720,781,912-byte retained prefix in the successor ZIP and appends the saved 12,158-byte original central directory virtually. The original directory contains 119 entries. The original internal SHA256SUMS.txt lists each of the 30 full FP32 objects, totaling 62,119,731,200 uncompressed bytes. For all 30, their SHA-256s agree with the publisher frame, the previous study's stream receipts and the archived payload ledger. Their original and successor central-directory sizes, CRCs, offsets and compressed lengths agree with each other and that ledger. This audit reread the small manifests and both directories. Whole-payload hash verification during this audit relied on the earlier stream receipts. [Original directory comparison](zip-identity.json) · [Earlier whole-ZIP recovery receipt](historical-recovery-receipt.json)

## Reproduction

Run the following from the repository root with Python 3 and Git. The first command reads pinned Git blobs and recreates the joins and sensitivity without network or large files. The second also verifies the two raw publisher JSON reports and the historical ZIP directory. The optional third command rehashes the entire original ZIP through its retained prefix and recovered directory on disk, without writing a restored archive.

```powershell
$audit = "research/prospective-audit/selfrun-common-input/external-demand/flash-next/exposure-audit/audit.py"
$zip = "$env:USERPROFILE/Downloads/logit-cache-market-20261207/market-prospective-complete-a2fc7da75823.zip"
python $audit
python $audit --reports "../flash-next-raw/results" --archive $zip
python ../delivery/restore_base.py $zip
git show 0493819fb9be3dea0761a16cbb9a5d0afa5dc66f:paper/decision-zh.tex | Select-String '0\.15866331'
git log -1 --format="%H %aI" --diff-filter=A 5b2893e01fe4a8d208edf887890996450df58930 -- results/reference-storage/rows.csv
```
