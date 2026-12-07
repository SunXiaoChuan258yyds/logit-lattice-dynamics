# Teacher bytes for a sparse-first, two-format audit

Each cell contains 24 documents with four positions per document. The registered sparse read first buys 96 × 512 × 12 = 589,824 bytes, then buys four FP32 teacher rows for each document it must open. The price of such a document is 16V bytes at vocabulary size V. The native read starts at four bits per token and adds the 2-, 2-, 4- and 4-bit planes in order until its directed bound certifies the same preselected incumbent at tolerance 0.0001 nat. Each native total includes the 44-byte RBP1 file header and the 96 eight-byte row headers once. Every byte count below is an integer.

| Model and corpus | Sparse FP32 documents | Registered sparse | First native depth | Progressive native | Sparse-first stop | Sparse-first total | Cheaper fixed scheme in hindsight |
|---|---:|---:|---:|---:|---|---:|---:|
| Pythia-160M, GUM | 20 | 16,687,104 | 8 | 4,829,996 | native 8 | 5,419,820 | 4,829,996 |
| Pythia-160M, SimpleWiki | 13 | 11,053,056 | 8 | 4,829,996 | native 8 | 5,419,820 | 4,829,996 |
| Granite-4.0-350M, GUM | 0 | 589,824 | 6 | 7,226,156 | top 512 | 589,824 | 589,824 |
| Granite-4.0-350M, SimpleWiki | 0 | 589,824 | 6 | 7,226,156 | top 512 | 589,824 | 589,824 |
| **Total** | **33** | **28,919,808** | | **24,112,304** | | **12,019,288** | **10,839,640** |

The new rule first checks the top-512 certificate. If it remains open, the reader keeps its sparse packet and checks each successively longer native prefix. If the 16-bit interval remains open, the reader resumes the registered sparse document order, checking the original directed bound after each FP32 document. The two Pythia cells each consumed one 589,824-byte sparse chunk followed by native ranges of 2,415,404, 1,207,296 and 1,207,296 bytes. Each Granite cell consumed one sparse chunk. None reached the FP32 fallback. The excess above the cheaper fixed scheme chosen per cell was 1,179,648 bytes, the two Pythia sparse packets. The hindsight column requires foreknowledge of the stopping depths.

The sparse and native certificates were generated in separate runs. After their outcomes became known, the replay used the sealed incumbent, the sparse integer upper bounds and the archived native intervals. It physically read and hashed the selected byte ranges in the displayed order. It did not rerun model inference, recompute the certificate from the candidate arrays, or time a joint production service. The earlier native readers evaluated each width separately. The cumulative totals describe a reader retaining each plane after its first request. Replay integrity checks outside the simulated request path read the complete sparse file and small manifests separately.

## One-time writes and retained teacher source

| Family (two corpora) | Sparse packet | Progressive native | Two packets | Original FP32 NPY | Sparse plus FP32 | Both packets plus FP32 |
|---|---:|---:|---:|---:|---:|---:|
| Pythia-160M | 1,179,648 | 19,318,360 | 20,498,008 | 38,633,600 | 39,813,248 | 59,131,608 |
| Granite-4.0-350M | 1,179,648 | 38,536,792 | 39,716,440 | 77,070,464 | 78,250,112 | 116,786,904 |
| **Total** | **2,359,296** | **57,855,152** | **60,214,448** | **115,704,064** | **118,063,360** | **175,918,512** |

Both encodings originate from the same FP32 source, which contains 115,703,808 payload bytes and two 128-byte NPY headers. The retained source permits sparse fallback on future abstentions. These amounts measure serialized output and source sizes. The audit writer also produced R16A mirrors totalling 57,855,152 bytes, giving 118,069,600 bytes of packet writes and 233,773,664 bytes with the original FP32 files. A service that holds the original teacher can generate each representation once. Model computation, codec CPU time, source scans, filesystem blocks and replication have separate costs. A service exposing only one encoding, or lacking a retrievable exact teacher after abstention, cannot implement the complete policy.

Charging one byte for each retained byte written once and one byte for each teacher byte queried, a fresh four-cell run costs 146,983,168 bytes for sparse plus its FP32 fallback, 81,967,456 for progressive native alone and 187,937,800 for both packets plus the FP32 fallback. This illustration excludes side inputs and transient mirrors. If a service already retains the same FP32 source for both strategies, adding native planes to sparse costs 57,855,152 bytes once and saves 16,900,520 per repetition of this exact query pattern. Under those equal byte weights the extra write is recovered on the fourth repetition. Other panels can have different stopping depths.

## Cold side inputs

The four-cell comparison below charges the common row metadata once per family, 18,390 bytes for Pythia and 18,260 for Granite. It charges the native manifest only for families that request native planes, 19,557 and 19,571 bytes respectively. An FP32 file header adds 128 bytes when that family opens its first dense document. The cold-candidate column adds the four Pythia and three Granite candidate NPY files once across the two corpora, 385,745,792 bytes in total. The primary teacher-traffic measure assumes these common candidates are already at the verifier. A source token-panel file used to reproduce the capture adds a separate 186,591 bytes across the families if retained.

| Policy | Teacher query bytes | Cold row metadata, used manifests and FP32 headers | With cold metadata | With cold metadata and candidates |
|---|---:|---:|---:|---:|
| Registered sparse | 28,919,808 | 36,778 | 28,956,586 | 414,702,378 |
| Progressive native | 24,112,304 | 75,778 | 24,188,082 | 409,933,874 |
| Sparse-first | 12,019,288 | 56,207 | 12,075,495 | 397,821,287 |
| Hindsight fixed-scheme choice | 10,839,640 | 56,207 | 10,895,847 | 396,641,639 |

Run from the worktree root with the archived capture and packet directories available.

```powershell
python research/prospective-audit/native/two-format/account.py --captures ../prospective-captures --packets ../prospective-native --output research/prospective-audit/native/two-format/accounting.json
```
