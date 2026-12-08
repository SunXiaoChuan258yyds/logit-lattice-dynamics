# Transfer to nine feed-forward projection recipes

The registered choice of a pure bitmap released 328 of 336 held-out three-file menus. The mixed bitmap released 330 at the same price under the pinned AVX2 assumptions. The forecast that pure would cover at least as many menus failed. With the common-offset reader, pure released 328 and mixed released 321. All seven point readers except the two native midpoints found the exact dense winner on every menu.

| Teacher and source | Menus | Pure AVX2 | Mixed AVX2 | Pure offset | Mixed offset | Native 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LFM2-350M, CPython | 84 | 84 | 84 | 84 | 84 | 84 |
| LFM2-350M, RFC | 84 | 76 | 84 | 76 | 77 | 76 |
| SmolLM2-360M, CPython | 84 | 84 | 78 | 84 | 76 | 57 |
| SmolLM2-360M, RFC | 84 | 84 | 84 | 84 | 84 | 82 |
| All | 336 | 328 | 330 | 328 | 321 | 299 |

Under AVX2, both bitmaps released 322 menus, only pure released six, and only mixed released eight. Every menu received at least one release. Under the common offset these counts were 320, eight and one; seven received neither release. Union counts use two independently priced files. All eligible actions from all twelve reader/depth combinations met tolerance against dense forward KL.

## Which comparisons changed coverage?

Let d, g and u denote down, gate and up feed-forward projections. A three-letter sequence repeats over zero-based block indices. On the LFM RFC panel, seven mixed-only AVX2 releases had the same winner ddd and runner-up dug, with a dense margin of 0.0060906903 nat/position. The signed upper bound on winner minus runner-up was 0.0023116202 for pure and 0.0000503736 for mixed, crossing the fixed 0.0001 threshold. The eighth depended on ugd and udg, whose dense margin was 0.0073211856. All six pure-only Smol CPython releases shared the pair dgu and dug. The pure upper bound was −0.0000723913, the mixed upper bound was 0.0001081230 and the dense margin was 0.0002657187. The native eight-bit midpoint selected dug on all six menus. Its paired certificate abstained. These counts reuse candidate files and contrasts.

| Physical record | Conditional AVX2 releases | Common-offset releases | Point exact winners | Point excess above tolerance |
| --- | ---: | ---: | ---: | ---: |
| Pure bitmap, high | 328 | 328 | 336 | 0 |
| Mixed bitmap, high | 330 | 321 | 336 | 0 |
| Pure int64 ID, high | 291 | 241 | 336 | 0 |
| Mixed int64 ID, high | 320 | 320 | 336 | 0 |
| Pure int64 ID, low | 262 | 110 | 336 | 0 |
| Native 8 | 299 paired | — | 330 | 6 |
| Native 4 | 35 paired | — | 274 | 62 |

## Corpus, models and byte accounts

Each public group has six texts and two next-token positions per text. The input digest and direct public sources are in [inputs.json](inputs.json). The CPython 3.10.10 document strings and six IETF Datatracker abstracts were fixed before inference. Selection used the first 64 whitespace-delimited words, or the entire shorter entry. Both panels used identical normalized text in both families. The previous designed, natural and QA panels were checked for identical excerpts. These are public, nonrandom document groups evaluated on two existing checkpoints that also appeared in the separate publisher study.

A Q4_0 baseline supplied an inventory control. Exactly one feed-forward matrix per layer was promoted to Q8_0. Three constant roles and six permutations gave nine actual GGUFs in each family. All LFM files have 239,755,552 bytes, of which 237,370,368 are tensor payload, and 75,497,472 promoted elements across 16 matrices. All Smol files have 244,847,232 bytes, of which 243,060,480 are tensor payload, and 78,643,200 promoted elements across 32 matrices. The reference hash, per-file hash, per-tensor hash/type and quantizer options are in the two objects files. A second build reproduced both baselines and all 18 candidate files byte-for-byte; both rounds removed the generated GGUFs after checking them.

| Panel packet bytes, six document headers included | LFM | Smol |
| --- | ---: | ---: |
| Pure bitmap / mixed bitmap / native 8 | 786,792 | 590,184 |
| Pure int64 ID, high | 786,696 | 590,136 |
| Mixed int64 ID, high | 786,696 | 590,184 |
| Pure int64 ID, low | 393,576 | 295,224 |
| Native 4 | 393,576 | 295,272 |

The pure and mixed bitmaps retained 14,337 and 6,144 probabilities per row on LFM, and 10,753 and 4,608 on Smol. Native uses the b13032 writer and paired peak box. The common-offset bound uses the two ordered binary32 subtractions. The AVX2 bound additionally requires the pinned PyTorch CPU summation and elementary-function assumptions. The writer verified Torch 2.6.0+cpu, the pinned DLL and qeval hashes, AVX2 capability, one thread, supported vocabulary sizes and finite records. The normalizer guard passed every scored record. On every one of 48 rows, all 36 unordered candidate pairs were checked against all twelve bound rules. All 20,736 resulting intervals contained the independent dense interval. The smallest endpoint slack was 0.00000254676 nat on LFM and 0.00000172075 on Smol. These checks apply to teacher imitation at the measured positions.

## Local ordering and replay

| Stage | Local Git commit |
| --- | --- |
| Protocol and directional forecast | `6c0b9a0fe93b2f5a3d9941bb8b776c0cfd60b471` |
| Excerpts and source hashes | `041ece2598cfab66a90f66e40334166c67841af1` |
| Physical packet hashes before candidate capture | `cba82aee55e04764e38dd43536083f4b68e319f7` |
| Tensor verification and blind-reader fix | `9c9d2c5b7565513f88ee56faa0b27c30d1deb47d` |
| Every candidate/packet choice before dense scoring | `75ad85a9ea839481aab861fb4192bfe844fee85a` |

The first blind run in each family failed on the first document. The progressive native reader reuses one code array across bit depths. Holding that array by reference exposed the eight-bit buffer to the four-bit guard. The corrected reader copies each prefix before fetching the next. No decision file had been created on either failed run. The original diagnostics remain in the manifest as the two `*-blind-stage.log` files, and the successful attempts appear as `*-blind-retry.log`. No corpus, model, format, budget, numerical guard or coverage threshold changed. The commits establish local relative ordering.

The raw file manifest lists 235 external files totaling 131,980,794 bytes under `../selfrun-common-input/heldout-layout` relative to the repository root. Its entries bind all teacher/candidate arrays, row identities, emitted packets, source responses, individual bounds and dense checks. The reference GGUFs and the pinned executables remain in their existing shared directories.

From this directory, `python -B audit.py --lock 75ad85a9ea839481aab861fb4192bfe844fee85a` independently recomputes every panel KL and every eligible action from the preserved data. Add `--regenerate` to regenerate and digest all twenty GGUFs. The two reveal files contain per-menu dense winners, eligible sets, point errors, both set differences and every aggregate KL. To replay the blind stage on the preserved artifacts run `../../../../../qeval-env/Scripts/python.exe -B blind.py FAMILY --lock cba82aee55e04764e38dd43536083f4b68e319f7`. For dense interval and point checks run `python -B reveal.py FAMILY --lock 75ad85a9ea839481aab861fb4192bfe844fee85a`, replacing FAMILY by `lfm350` or `smol360`. The registered inputs and the capture, physical writer, blind reader and reveal stage have separate entry points.
