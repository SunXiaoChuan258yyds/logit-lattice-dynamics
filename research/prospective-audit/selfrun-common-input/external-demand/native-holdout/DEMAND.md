# Conversion at the published candidate counts

On the measured eight-position panels, converting an existing lossless packet would save bytes in four of the six cases **if each published candidate required a separate read**. A policy using the earlier Qwen3.5-4B measurement alone chose the same action in every case as the four-chunk pilot from each target archive. Both were correct in five of six cases. If all candidates share one read, retaining the existing packet saves bytes in all six. Answering the original published ranking from the results table requires no additional teacher-archive read.

This is a retrospective sensitivity analysis. The candidate counts come from public evaluation records. The target pilot sizes were frozen before the holdout was read. The count-based comparison and the Qwen3.5-4B transfer rule were specified later. The six reference archives represent **three evaluation operators**. Their publications document scored candidates and, in one case, a repeated run. They do not record a storage trace, buyer spending, future reuse, or how many times the teacher bytes crossed any particular device boundary.

## Candidate evidence

| Evaluated reference | Candidates used for sensitivity | Source of the count |
|---|---:|---|
| eaddario Qwen3.5-9B | 12 | Twelve different candidate logs match twelve card rows on both candidate PPL and mean KLD, including separately labeled local, naive, Bartowski and Unsloth files. All give base PPL 7.740724. The native header gives 386 chunks of 768. |
| eaddario Granite 4.1-8B | 8 | Eight score logs share base PPL 8.691178. The table calls two rows Q2_K. The distinct loader filenames identify Q1_L and Q2_K, with KLD 2.889523 and 0.644965. The native header gives 376 chunks of 768. |
| eaddario Gemma 4-26B | 7 | Seven loader filenames and seven pairs of reported scores match. All logs and the card give base PPL 6617.791728. We retain that unusual published value. The archive contains 384 chunks of 768. |
| eaddario K2-Horizon-MoVA | 8 | Eight different score-file names each match a unique card row by both metrics and give base PPL 7.327203. These trimmed logs omit the loader line. The archive contains 275 chunks of 1,024. |
| ttindall Qwen4 | 2 | The run record names the exact native SHA-256 and successful 100-chunk runs for Q6 and IQ4, with the same Halocline base PPL 7.5257. A second Q6 run uses the same reference and reproduces its score. This gives three recorded executions of two candidates. Reference generation reports PPL 7.5364. Both run records use the same teacher file. |
| devvexus Qwen3.8 web | 14 directly attributed; 28 broader | The release gives a separate web KLD for each of seven MS and seven UD3 files. The author identifies a common BF16 reference, 128 chunks of 512, and the MS and stock evaluators. The web reference-generation log names the exact file and corpus and reports PPL 8.7545. A further three KT and eleven EXL3 configurations have cross-corpus aggregate scores under other engines against the same stated reference. We show the broader count separately. |

The eaddario cards describe evaluation against their saved WikiText-2 teacher. For each repository the archived 20-byte header establishes the physical dimensions. Shared printed base PPL, distinct labels, the log object IDs and the per-candidate card match support the linkage. The trimmed candidate logs omit the reference file SHA and full run command, so their linkage is weaker than Halocline's direct hash. Counts cover published configurations with reported KLD. In particular the 14–28 scenarios do not bound undisclosed trials or physical I/O. [Four eaddario cards and native identities](roster.json) · [Log records used by the offline replay](demand-evidence.json.gz) · [Two Halocline runs](https://github.com/T-Crypt/halocline/blob/2508291a1b52057072111b2cc3e41f915553d1a7/evals/2026-12-04/a3b-gdn-a3b-and-kld/README.txt) · [Repeated Q6 run](https://github.com/T-Crypt/halocline/blob/2508291a1b52057072111b2cc3e41f915553d1a7/evals/2026-12-04/a3b-midada-q6kxl/README.txt) · [Mad Shift per-text table](https://huggingface.co/devvexus/Qwen3.8-27B-MS/blob/8440911ff4d2c871283e92fee3313106fbe41664/README.md#files) · [Web reference writer log](https://huggingface.co/datasets/devvexus/ms-kld-reference/blob/7e0322af8c93eb99847d616281f91cbdc9d980cb/qwen3.8-27b/base_web.log)

## Bytes moved on the measured holdout

Let \(A,F,E\) denote the actual framed raw, ordinary lossless and effective sizes from the four held-out chunks. Each has two positions. The complete lossless control includes the same framing and chooses the smallest of four compression modes per row. With that packet already available, \(R\) reads and a one-off conversion from input of size \(I\), saving equals \(R(F-E)-I-E\). The sign compares conversion with keeping the full lossless packet. When creating both alternatives from the same original source, their respective totals are \(A+(R+1)F\) and \(A+(R+1)E\), including one source read and one packet write apiece. A streamed writer can omit the common source read from both totals without changing the difference. All figures below are bytes for the eight positions. They do not extrapolate sampled sizes to the complete archive.

| Panel | Distinct candidates \(K\) | Saving, read raw to convert | Saving, read full to convert | Fresh full, total | Fresh effective, total | Fresh saving | All share one read, convert existing full |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-9B | 12 | −2,252,308 | +1,430,601 | 7,751,407 | 5,739,592 | +2,011,815 | −271,704 |
| Granite 4.1-8B | 8 | −1,265,407 | +150,188 | 3,319,925 | 2,788,871 | +531,054 | −262,854 |
| Gemma 4-26B | 7 | −4,168,746 | −53,996 | 4,834,300 | 4,728,396 | +105,904 | −133,424 |
| K2-Horizon-MoVA | 8 | −2,536,158 | +1,041,821 | 7,901,989 | 5,995,366 | +1,906,623 | −441,108 |
| ttindall Qwen4 | 2 | −3,925,384 | −203,265 | 4,727,707 | 4,428,178 | +299,529 | −303,108 |
| devvexus web, per-text | 14 | −2,514,388 | +1,219,611 | 7,566,271 | 5,867,626 | +1,698,645 | −252,548 |
| devvexus web, broader | 28 | −928,986 | +2,805,013 | 10,919,509 | 7,635,462 | +3,284,047 | −252,548 |

The first five numerical cost columns assume \(R=K\). For one shared read, converting an existing full packet costs an extra \(2E\); fresh encoding still saves \(2(F-E)\). Between these endpoints the saving is linear in actual reads. If the alternative is keeping a raw, uncompressed packet, use \(R(A-E)-A-E\) instead. Its larger saving compares against a weaker storage baseline. Selecting the winner of an already published table incurs zero additional teacher bytes. That option answers the historical question but does not evaluate a new candidate.

## Frozen pilot versus one transferred threshold

For an existing complete packet, convert at the first integer \(R\) strictly exceeding \((F+E)/(F-E)\). The earlier Qwen3.5-4B run measured \(F=2,616,901\), \(E=1,538,504\) over 64 positions. Its rule is **convert at four or more reads**, without inspecting any teacher rows in the new archive. The earlier corpus, panel framing and sample size differ from the target panels. The comparison asks whether this inexpensive rule nevertheless makes better or worse choices at the published candidate counts. [Qwen3.5-4B physical measurements](../cross-evaluator/encoded.json) · [Frozen target pilots](forecast.json) · [Independent holdouts](holdout.json)

| Panel | First positive read, target pilot / observed | Target pilot at \(R=K\) | Transferred rule at \(R=K\) | Holdout action |
|---|---:|---|---|---|
| Qwen3.5-9B | 9 / 3 | Convert | Convert | Convert |
| Granite 4.1-8B | 6 / 6 | Convert | Convert | Convert |
| Gemma 4-26B | 6 / 12 | Convert | Convert | Keep |
| K2-Horizon-MoVA | 5 / 4 | Convert | Convert | Convert |
| ttindall Qwen4 | 4 / 5 | Keep | Keep | Keep |
| devvexus web, either count | 4 / 4 | Convert | Convert | Convert |

| Existing-full policy | Four eaddario families | Two outside operators | All panels |
|---|---:|---:|---:|
| Target-specific pilot | 3/4 | 2/2 | 5/6 |
| Transferred Qwen3.5-4B threshold | 3/4 | 2/2 | 5/6 |
| Always convert | 3/4 | 1/2 | 4/6 |
| Always keep | 1/4 | 1/2 | 2/6 |

Both informed policies make the same error on Gemma, costing 53,996 bytes. The target-specific pilot paid for access to four additional original chunks and their encoding. Its preparation is separate from the table's conversion costs. In the raw-input conversion scenario, every target pilot forecasts “keep” at its published count and every holdout agrees, so always keeping scores 6/6. The two devvexus counts are two readings of one archive and contribute one outcome to each denominator.

Local processing time remains a separate quantity. On these eight-position targets, the earlier three-repeat warm-cache timings put raw-to-full writing at 0.236–0.925 s, raw-to-effective writing at 0.193–0.589 s and full-to-effective conversion at 0.204–0.705 s. The measurements are elapsed times for CPU work plus local I/O. These numbers include canonicalization, compression, framing and an ordinary file write. They do not measure the operators' scoring, storage, or billing. Run `python -I -S -B demand.py` for the named counts, byte ledgers and policy comparisons. `--json` includes every candidate label and source reference, frozen-pilot balances at the published counts, and the alternative raw and shared-read scenarios. [All measured timings](local-cost.json) · [Offline script](demand.py)

A later [measured conversion during the first required read](fused/README.md) charges that scan once. It changes the conditional Gemma saving from −53,996 to +12,716 bytes at seven independent scans.
