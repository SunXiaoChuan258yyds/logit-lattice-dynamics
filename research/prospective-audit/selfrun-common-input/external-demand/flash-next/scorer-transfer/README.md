# The same two candidates under three published score definitions

All three scores choose XeStrata on the 40-position Flash Next sample. They agree on the strict winner at all 40 positions and in all ten four-position document means. They give measurably different KL values. At one position the 513-cell and full-vocabulary definitions differ by 0.016840 nats for one candidate. This is a retrospective comparison of locally applied scoring rules. The original Radiance competition evaluated Qwen3.8-27B on a different corpus. [Original Flash scoring contract](https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits/blob/5294aa9ab94b0956742fc4c6528c21c1c3c08e42/compare.py) · [Original Radiance score](https://huggingface.co/datasets/StillDeadcode/qwen3.8-27b-quant-challenge/blob/2dcf0061cb683152742b904e2965ce7cd92b2da6/tools/score.py)

| Mean KL difference, turboderp minus XeStrata | 40-position mean |
|---|---:|
| Original Flash full-vocabulary FP64 | +0.009211079325 |
| llama-perplexity b13032 native | +0.009140285655 |
| Radiance 512-head-plus-tail score on the Flash rows | +0.009143178670 |

| Two scoring rules | Largest absolute difference in an individual candidate loss | Largest change in a position's paired difference | Largest change in a document's mean paired difference |
|---|---:|---:|---:|
| Full-vocabulary and native | 0.003646103 | 0.000747177 | 0.000208607 |
| Full-vocabulary and 513-cell | 0.016839824 | 0.001903938 | 0.000541941 |
| Native and 513-cell | 0.019738750 | 0.001156762 | 0.000380464 |

All three maximum point-gap changes occur at wiki2_r3, scored offset 660. Every position and document gap is in `scores.json`; `summary.json` records both original values and the location at each maximum. The owner's two full-KL position vectors were already public. They predict the same sample winners under all three definitions here. For a later candidate with unknown within-tail changes, a 513-cell file alone does not determine full-vocabulary KL.

## Scoring details

Only the 248,077 real vocab IDs, in ascending order, enter the score. The native writer receives the valid FP32 teacher row. Its record includes a zero uint16 alignment word past the last word, which contributes no model probability. A pinned Windows x64 scalar build of the unmodified b13032 writer and token scorer uses UCRT and disables FP contraction. The target is the actual following WikiText token in every selected row. Active native coordinates range from 45 to 67,348 with median 839.5. All 40 actual next tokens fall in the active set. Existing boundary fixtures cover inactive labels separately. The source, compiled unit, compiler, DLL and UCRT hashes are in the machine record.

For the counterfactual 513-cell file, sort the original teacher values descending, breaking exact ties by smaller valid ID. Compute the teacher log probabilities in FP64, write the chosen log probabilities as FP32, and sum the omitted probabilities over the full row before storing their FP32 mass. The reference also contains the genuine target NLL, teacher entropy, next tokens and all selected-row mask bits in the specified file types. The official scorer was retrieved from the pinned HF revision; its SHA-256 is `bd818a5f7824e1798bcf809f2b98765343ca8600acd8823d96da4acd031308f7`. Its unchanged `score_rows` normalizes the candidate in FP64, sums candidate probability outside the stored IDs directly, and renormalizes the rounded teacher cells. It operates on the stored 512 IDs even when there is a tie at the boundary. The local transfer has 21/40 boundary ties; its ID rule is an explicit construction choice. Omitted teacher mass ranges from 0.000004101 to 0.077102. The private leaderboard's actual ID choices, rows and candidate outputs are separate. [Binary schema and operators' instructions](https://huggingface.co/datasets/StillDeadcode/qwen3.8-27b-quant-challenge/blob/2dcf0061cb683152742b904e2965ce7cd92b2da6/README.md)

## Native byte identity and cost

For each of the 40 rows and both genuine candidates, the sparse service matched all 12 IEEE output fields bit for bit against the source scorer. All 960 field comparisons also passed for the scoring-equivalent archive and the archive restoring the entire native word sequence. Thirty-four rows chose explicit active IDs and six chose bitmaps. The compressed scoring-equivalent record opens back into a native-score-equivalent row. The direct service opens into ordered active log probabilities, the teacher's top ID and the target log probability.

| Physical format | Ten documents, bytes | Encoding after common native writer, s | Buffered physical write, s | Shared read/score, median wall s | Shared read/score, median CPU s | Separate reads, median wall s |
|---|---:|---:|---:|---:|---:|---:|
| Literal native | 19,847,560 | 0.006 | 0.178 | 0.738 | 0.672 | 0.783 |
| Lossless native compression | 666,818 | 2.767 | 0.093 | 0.889 | 0.766 | 0.847 |
| Compressed scoring-equivalent native | 466,255 | 3.374 | 0.084 | 0.795 | 0.719 | 0.915 |
| Direct sparse service | 1,145,288 | 0.136 | 0.038 | 0.480 | 0.422 | 0.531 |

Each layout pays the same 80-byte context header per four-row document and four bytes per embedded row length. The literal row pays its dispatch tag. The common native writer cost 0.277 s. The upfront authenticated read and valid-column extraction took 0.972 s for the teacher and 0.919 and 1.046 s for the two candidates. Each service trial opens each of ten documents once, decodes each row once and scores both candidates from memory; the separate-read control reopens each document for each candidate. The three shared wall times for the direct sparse reader were 0.480, 0.487 and 0.453 s. The literal reader took 0.852, 0.738 and 0.727 s. The results describe warm files, one Windows machine, one scalar backend and concurrent workstation conditions. They exclude model inference, network access, compilation, sustained cold-storage latency and the cost of the originally published captures. The author's full-KL row lookup supplies the fixed requests' cheaper historical control.

To recompute summary statistics offline, run `python -B summarize.py`. To recreate the packets and rerun the scalar parity tests from the previously captured 120 Flash ranges, run `python -B compare.py`. If the standalone upstream scoring script is absent, `python -B compare.py --fetch-scorer` retrieves only its pinned 7,908 bytes and verifies its SHA-256. Both original quantization programs and model weights stay outside the scoring run. The on-disk physical packets and the small transported Radiance reference are in `../flash-next-raw/scorer-transfer` relative to the checkout root. A new run revalidates deterministic score bytes and leaves the original measurement times in place.
