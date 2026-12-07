# Choosing a TinyLlama release under a 512 MiB model-file budget

Eight disjoint 12-article panels each compared five runnable three-bit TinyLlama-1.1B-Chat-v1.0 files. On every panel qeval top-128, the stock-style 16-bit point score and the progressive certificate selected the strict dense KL winner. The progressive policy saved 11,136,000 teacher bytes against direct 16-bit certification with the same default (44.24%). It took 41.24 local wall seconds across eight decisions, versus 22.37 seconds for the direct comparator. The cheap default was correct in every panel, so the trial observed zero corrections. [Sealed predictions](predictions.json) · [Dense outcomes](results.json)

The 536,870,912-byte budget comes from the default writable volume of AWS Lambda. The modeled application stages a single model with its runtime in the code image. Six panels selected IQ3_S (500,876,192 bytes, leaving 35,994,720), and two selected IQ3_M (516,195,232 bytes, leaving 20,675,680). The published Ollama default Q4_0 occupies 637,699,456 bytes. All timings below were measured on a local Intel Core Ultra 9 185H CPU. [AWS Lambda storage](https://docs.aws.amazon.com/lambda/latest/dg/configuration-ephemeral-storage.html) · [Complete inventory](inputs.json)

## Original gate and revised comparison

The original two-channel, six-candidate comparison failed before inference. Both distributors used the same ordered vocabulary, but their native b13032 tokenizers produced different 128-token prefixes for all 96 articles. The amended comparison used five candidates from mradermacher's importance-matrix release. Their native input IDs agreed on every article. We passed precisely those IDs to the original Ollama F16 reference. The resulting KL measures the quality of the five deployable candidates on their actual tokenized inputs. All seven GGUF files passed publisher SHA-256 authentication. The five admitted models have distinct named-tensor payloads. [Pre-inference protocol](PROTOCOL.md) · [Recorded six-candidate failure](tokenizer-preflight.json) · [Pre-inference amendment](AMENDMENT.md) · [Full-file preflight](preflight.json)

Original protocol commit `32d796c30b6cb3baba8ab9b3026517379b6f4bfa`, amended protocol commit `974cad83630cdcc26c07ded93a670224eba5ae4c`, and packet forecast commit `ae985fd4f952e5e6c0b0ce05754ba62eb3bd79ed` precede their respective gates. Forecast file SHA-256 is `95595f325ffc35204e51b292b284afeac2311fcc40f3f87b3fe4023d3c7d19c9`.

## Eight released decisions

The margin is dense mean KL of the runner-up minus that of the selected candidate in nat/token. The tolerance was 0.0001. Paid bytes include the 73,920-byte qeval packet. Each direct decision bought 3,146,348 teacher bytes, including qeval.

| Panel | Selected file | First certified bits | Dense winner KL | Dense margin | Paid bytes | Progressive wall s | Direct wall s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | IQ3_S | 8 | 0.056574 | 0.004945 | 1,610,348 | 9.750 | 7.455 |
| 2 | IQ3_S | 6 | 0.074769 | 0.014351 | 1,226,348 | 3.163 | 2.208 |
| 3 | IQ3_S | 8 | 0.066104 | 0.005281 | 1,610,348 | 4.576 | 2.143 |
| 4 | IQ3_S | 12 | 0.066764 | 0.000718 | 2,378,348 | 5.576 | 2.188 |
| 5 | IQ3_M | 8 | 0.052321 | 0.004409 | 1,610,348 | 4.253 | 2.162 |
| 6 | IQ3_S | 12 | 0.067528 | 0.001038 | 2,378,348 | 5.369 | 2.166 |
| 7 | IQ3_M | 8 | 0.056496 | 0.005277 | 1,610,348 | 4.454 | 2.076 |
| 8 | IQ3_S | 8 | 0.076363 | 0.003804 | 1,610,348 | 4.100 | 1.973 |

Four bits withheld a genuinely adequate qeval choice on all eight panels. Each escalation was unnecessary in hindsight to achieve the tolerance. One panel first certified at six bits, five at eight, and two at twelve. Dense fallback, changed adequate choices, corrected material qeval errors, unresolved final actions, and final errors were all 0/8. Every panel had exactly one candidate within tolerance. The qualified action was also the unique strict dense winner. The preregistered byte-saving criterion passed and the preregistered material-error correction criterion failed. The packet file contains all ten pairwise intervals at all five widths for every panel. [Packet predictions](predictions.json) · [Dense per-document means and pairwise checks](results.json)

## Traffic and local cost

| Policy or comparator | Paid teacher bytes over eight panels | Reader wall s |
|---|---:|---:|
| qeval top-128 point | 591,360 | 6.572 |
| Stock-style native 16-bit point | 24,579,424 | 1.874 |
| Progressive native certification, omitting common qeval | 13,443,424 | 34.670 |
| Direct native 16-bit certification, omitting common qeval | 24,579,424 | 15.798 |
| Progressive certification with qeval | 14,034,784 | 41.241 |
| Direct 16-bit certification with qeval | 25,170,784 | 22.370 |

The first qeval call included Torch initialization (5.34 s). Candidate verification, preparation and qeval servicing were timed once per panel and charged to each policy that used them. The progressive clock stops at the first guarantee. Later stages are captured for the scientific table. Direct 16-bit certification ran independently on the interleaved full-word file. Its stock point uses the archived portable implementation of the b13032 truncated per-row scoring operations. These are single elapsed runs with shared filesystem caches. The median complete progressive decision took 4.52 s versus 2.16 s for the complete direct comparator. [Cost receipts](costs.json) · [Packet reader](reader.py)

Native paid prefixes at 4, 6, 8, 12 and 16 bits occupy 768,428, 1,152,428, 1,536,428, 2,304,428 and 3,072,428 bytes per panel. An unproved 16-bit decision would buy a complete 6,144,128-byte FP32 teacher NPY and recompute against every rival. The frozen scientific reveal did so for all eight panels and required 9.19 s in total. Online fallback traffic was zero. Each policy also had access to five candidate arrays totaling 30,720,640 bytes per panel. Shared row and packet metadata totaled 80,228 bytes across eight panels. The local verifier hashes packet and candidate content for integrity. Paid teacher traffic measures the distinct representation bytes needed by the policy, and filesystem cache hits or hash re-reads do not imply additional network purchases.

The seven original model files occupy 5,141,482,720 bytes. Their observed acquisition window, including resumed downloads, was 1,239.75 s. Full-file and tokenizer audit took 23.18 s. Six models performed 576 document forwards (73,728 input tokens, four CPU threads, 717.14 s in total). Native and qeval packet production took 1.27 s and 8.26 s respectively. Registry transfer retries have no measured wire-byte counter. [Model and production costs](costs.json) · [Raw payload digest index](raw-index.json)

## Sample and replay

There are 96 distinct article IDs, titles and text digests and 384 scored positions. Entries 17 through 112 of the frozen external 128-article frame were split consecutively. The four positions in an article share its text. Panels share the corpus, model menu and teacher. Eight articles overlap each earlier Qwen and Smol audit on different architectures. The eight-panel counts describe this fixed sample. They supply no deployment-population rate or AWS latency estimate. [Article manifest](inputs.json)

From a checkout, `python -B research/prospective-audit/tiny-deployment/verify.py` recomputes each certified action, all event counts, the per-panel costs, outward containment and the aggregate accounting using the committed small receipts and the Python standard library. To check complete raw model, candidate and packet bytes as well, pass `--raw PATH/TO/tiny-deployment`. The full numerical path uses the archived b13032 CPU runtime and pinned qeval environment. Run `capture.py audit`, `capture.py capture`, `capture.py pack`, `reader.py`, and then `reveal.py --prediction-sha256 DIGEST` against the raw directory. The stored predictions contain recorded elapsed times, so replayed numerical forecasts should be compared separately from new hardware timings. [Read-only verifier](verify.py) · [Exact raw payload index](raw-index.json)

