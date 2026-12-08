# Teacher-time purchase across GGUF publishers

The frozen experiment comprises two pretrained base checkpoints, four independently packaged candidate files for each, and twelve new two-position requests per checkpoint. All four menus for a document use the same two teacher positions. Pythia and Smol share documents and the mradermacher publisher. Their other publishers differ. Each candidate derives from its library's upstream teacher. The number of statistically independent model families is two at most.

[Study protocol](PROTOCOL.md) · [Immutable source files, complete digests, texts and publisher-card hashes](sources.json) · [Tokenizer IDs, selected positions, equal graph configurations and named tensor digests](frame.json)

The four actions in each library are the two formats from mradermacher's i1 repository and the same two labels from a second publisher. All ten downloaded files, including the two F16 teachers, passed full content hashes. All four candidates in each library have distinct named tensor contents, excluding headers, offsets and padding. The tokenizer lexical mapping and evaluation tokens agreed among all five files in each family.

| Upstream | Publisher I | Publisher P | Formats 0 / 1 | Vocabulary |
|---|---|---|---|---:|
| EleutherAI Pythia-70m-deduped | mradermacher i1 | TensorBlock | Q2_K / Q3_K_M | 50,304 |
| HuggingFaceTB SmolLM2-135M base | mradermacher i1 | QuantFactory | Q4_K_S / Q4_K_M | 49,152 |

The main cost unit is the request for all four menus of one document. Dense checks bound the true forward-KL differences on the fixed binary32 arrays. The acquisition and experiments used b13032 CPU llama.cpp, four inference threads, one numerical-library thread and the preceding study's trusted writer and physical readers. The Git history supplies local ordering of locks. There was no external time authority.

## Prospective result

Each library had three mixed-cache slots among its twelve dated addresses. In both libraries the teacher-only ranking allocated them to 1821, 1837 and 1841. The registered direction was a strict increase in the number of released menus for each selected document. Only Pythia in 1837 improved (three pure releases, four mixed). All other documents had four releases under both methods. On the 24 document batches the forecasting rule recorded 1 true positive, 5 false positives, 18 true negatives and 0 false negatives. The always-negative forecast correctly classified 23 documents compared with 19 for the teacher forecast. The chronological three-slot allocation classified 17 correctly. The file-only rule predicted an increase on all 24 purchases and classified one correctly. No population inference is implied.

| Menu family | Both release | Only mixed | Only pure | Neither |
|---|---:|---:|---:|---:|
| Cross publisher, fixed format | 47 | 1 | 0 | 0 |
| Within publisher, close formats | 48 | 0 | 0 | 0 |

The six purchased mixed files captured the sole extra release, giving 96 certified menus compared with 95 for the equal-capacity chronological purchase and always-pure. Always-mixed also certified 96. Every release was valid at the registered tolerance. The pooled success criterion failed on classification accuracy and the required true positive in each library. Counts, per-menu subgroups, baseline confusion matrices, exact scores and fallback calls are in the replay. [Teacher forecast](prediction.json) · [Blind release decisions](decisions.json) · [Independent dense bounds](dense.json)

## Measured service

Each entry is a sum over twelve document batches of the median of three paired repeats, in seconds. Candidate inference is charged to each policy. The same four candidate outputs and certified partitions were shared within a repeat. Each direct run used a fresh teacher. Each partial robust batch loaded the teacher once and scored the union of candidates from its unresolved menus. The Pythia false negative for pure incurred one such call in each repeat. Every other cache batch ran without a teacher. Direct used twelve calls per library per repeat.

| Library | Direct | Always pure | Always mixed | Teacher selection | Chronological selection |
|---|---:|---:|---:|---:|---:|
| Pythia | 9.833 | 9.219 | 9.930 | 9.229 | 9.345 |
| Smol | 16.122 | 13.711 | 14.221 | 13.862 | 13.830 |

The forecast that direct beats mixed succeeded on Pythia and failed on Smol. Always-pure was faster than the teacher-based allocation on both, by 0.010 and 0.151 seconds respectively. These are observed wall times at the frozen workload and cache state. Each physical document cost exactly 100,668 bytes on Pythia and 98,364 on Smol under either purchase. The total reader-side deadline can favor a cached policy even when two available caches provide the same correct choice.

The frozen screen required constructing both prospective packets and computing four proxy interval widths. A separate replay measured 2.639 seconds in total for that work on Pythia against 0.120 seconds to always encode pure. The corresponding figures on Smol were 2.775 and 0.125 seconds. The additional producer expense never broke even against always-pure at these observed reader costs. Against repeated *direct* service, the conditional warm-process break-even for the screened allocation is six complete twelve-batch uses on Pythia and two on Smol. These calculations charge the one-time live teacher (0.458 and 1.591 seconds), assume repeat medians persist, and exclude process setup. Across the supplemental screen replay, Torch initialization took 3.128 seconds and compiler setup took 0.560 seconds. [Three service repetitions and actual fallbacks](timings.json) · [Separate screen replay](screen-cost.json) · [Complete scores and costs](summary.json)

## Post-reveal physical check of the one mixed-only release

The 1837 Pythia Q3_K_M contrast is KL(imatrix) minus KL(TensorBlock). Its reference interval is [0.02851805398, 0.02851805419] nat/position. The common-offset pure interval crosses zero at [−0.01386119, 0.04945648], and mixed certifies the TensorBlock release at [0.01440151, 0.04226515]. A targeted finite-FP32 construction changed every one of the 39,299 omitted logits in each row. The complete 100,668-byte pure record matched byte for byte and the mixed bytes changed. The alternate dense interval is [0.00865072135, 0.00865072393], still favoring TensorBlock. The two conditional tail distributions moved by total variation 0.85848 and 0.90363. Whole-vocabulary total variations were 0.003694 and 0.019585. The first and second rows have 0.004303 and 0.021674 reference tail probability respectively. The dense worlds are unconstrained finite-FP32 logits, only the reference world is supplied by the original model pipeline.

Retaining the exact reference head probabilities and the rank bound certifies [0.00861549, 0.04353152] over **all** admissible tail allocations. If the physical pure reader additionally receives a valid uniform max-centered log-normalizer error bound of 0.004 nat, its interval on the recorded bytes is [0.00445295, 0.04500463]. A bound of 0.016 permits both signs. The earlier AVX2 guard excludes this vocabulary size. The result here is a difference between the preregistered common-offset readers. A separate exploratory sensitivity sweep allowed nonuniform position weights after the equal-weight result was known. It produced no interval of weights on which mixed certified incompatible actions in both physical worlds.

[Constructed rows, file hashes and dense comparisons](witness.json) · [Omitted mass and conditional certificates](witness-detail.json) · [Exploratory weight sweep](weighted-witness.json)

## Reconstruction

The complete raw weight inventory is 993,424,352 bytes. The acquisition script streams public immutable file ranges and verifies their SHA-256 digests. Large model bytes and captured arrays live in the checkout's sibling directory publisher-forecast-raw. The checked-in files retain the compact reader outputs and measurements. Independent recomputation of the classifications and service prices needs Python 3.10+ only. Re-running the native experiment requires the Windows x64 dependencies and source binaries from the preceding study, with the LF working-copy bytes of the original repository. [Native dependency and recovery instructions](../service-trial/acquisition/README.md)

From the checkout root, run the following in PowerShell. For an existing completed checkout, the alternate output paths keep the historic wall times. The physical scan and dense results compare against the frozen hashes. A standalone replay checkout needs the original local lock commits to bind the sequencing checks. The protocol and manifests also document the actions for independent implementation.

```powershell
$d = "research/prospective-audit/selfrun-common-input/publisher-forecast"
$raw = "../publisher-forecast-raw"
$qpy = "../qeval-env/Scripts/python.exe"
python -B "$d/replay.py"
python -B "$d/assets.py" acquire
python -B "$d/native_ops.py" frame
python -B "$d/native_ops.py" teacher --lock f9b4d67 --out "$raw/rebuilt-teacher.json"
& $qpy -B "$d/study.py" predict --lock a0661fe --out "$raw/rebuilt-prediction.json"
python -B "$d/native_ops.py" candidates --lock 25329e1 --out "$raw/rebuilt-candidates.json"
& $qpy -B "$d/study.py" blind --lock (git rev-parse 25329e1)
& $qpy -B "$d/study.py" reveal --lock (git rev-parse cc1f040)
& $qpy -B "$d/witness.py"
& $qpy -B "$d/witness_detail.py"
& $qpy -B "$d/weighted_witness.py"
& $qpy -B "$d/measure.py" --lock a83cc68 --out "$raw/rebuilt-timings.json"
& $qpy -B "$d/price_screen.py" --lock 25329e1 --out "$raw/rebuilt-screen-cost.json"
```

For a clean regeneration the original blind and dense JSONs were written with the full 40-character commit IDs in the output lock fields. Expand the short IDs with git rev-parse before running stages that compare their output against an existing file, or supply a fresh alternate output path. The model acquisition command accepts --proxy for a working HTTPS proxy. Where external libraries differ, preserve mismatches visibly. A new timing run can have different durations and is a separate observation.

