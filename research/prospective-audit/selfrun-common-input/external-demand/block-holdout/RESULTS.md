# Selection on withheld WikiText blocks

A simultaneous family of 96 candidate contrasts covered 96 native differences. Of 64 public-menu replays, the registered buyer issued 11 switches away from the published corpus winner. 11 improved the local native decision. It withheld 0 proposed switches. The point minimizer passed the strict test on 63/64 menus and the tolerance test on 63/64.

Across the 16 equally weighted blocks, the operational policy improved 6, worsened 0 and tied 10. Mean reduction in excess KLD was 0.002555191 nat and the median was 0.000000000. The leave-one-block-out means range from 0.001260667 to 0.002725537. The exact 95% finite-population interval for strictly improved blocks is 58–237 of 370 (15.68%–64.05%). At least one true public reversal over 0.0001 nat was possible in 6/16 blocks, with a 95% interval of 58–237 of 370.

## Competing selection rules

| Rule | Menus | Local native winner | Mean excess, nat |
|---|---:|---:|---:|
| Public corpus ranking | 64 | 53 | 0.002555191 |
| Registered certified switch | 64 | 64 | 0.000000000 |
| Unrestricted count point estimate | 64 | 64 | 0.000000000 |
| Larger GGUF | 64 | 21 | 0.006120700 |
| Old block 147 pilot | 64 | 53 | 0.002555191 |
| Literal prefix at actual count size | 64 | 53 | 0.002555191 |
| One literal row at the common cap | 64 | 37 | 0.003230368 |
| Exact compressed prefix at actual count size | 64 | 43 | 0.003282072 |
| Four literal rows | 64 | 45 | 0.002915714 |
| Sixteen literal rows | 64 | 55 | 0.000214586 |
| All 32 literal rows | 64 | 64 | 0.000000000 |
| Targeted publisher (April) | 48 | 40 | 0.001488610 |
| Always Bartowski (October) | 16 | 13 | 0.005754934 |
| Always Unsloth (October) | 16 | 1 | 0.005433498 |
| Always mradermacher (October) | 16 | 2 | 0.008923628 |

Each decision uses exactly 32 registered source positions in one window. For each source menu the following counts give the published winner, certified policy, and compressed native prefix that reached the local native minimum.

| Menu | Public | Certified | Compressed prefix |
|---|---:|---:|---:|
| April target/naive | 12/16 | 16/16 | 11/16 |
| April target-B/Bartowski | 16/16 | 16/16 | 12/16 |
| April target-U/Unsloth | 12/16 | 16/16 | 11/16 |
| October three makers | 13/16 | 16/16 | 9/16 |

| Block | Menu | Public | Certified | Realized KLD reduction |
|---:|---|---|---|---:|
| 82 | April target/naive | target | naive | +0.043249566 |
| 82 | April target-U/Unsloth | target-U | unsloth | +0.009829802 |
| 82 | October three makers | oct-bartowski | i1 | +0.011046399 |
| 96 | April target/naive | target | naive | +0.009025227 |
| 96 | October three makers | oct-bartowski | unsloth | +0.078866963 |
| 301 | April target-U/Unsloth | target-U | unsloth | +0.001397817 |
| 62 | April target/naive | target | naive | +0.003614368 |
| 62 | April target-U/Unsloth | target-U | unsloth | +0.002954534 |
| 292 | October three makers | oct-bartowski | i1 | +0.002165579 |
| 314 | April target/naive | target | naive | +0.000482105 |
| 314 | April target-U/Unsloth | target-U | unsloth | +0.000899852 |

| Block in draw order | Mean gain over four menus, nat | Improved switches | Exact prefix rows |
|---:|---:|---:|---:|
| 82 | 0.016031442 | 3 | 4 |
| 328 | 0.000000000 | 0 | 4 |
| 156 | 0.000000000 | 0 | 5 |
| 96 | 0.021973047 | 2 | 6 |
| 78 | 0.000000000 | 0 | 3 |
| 208 | 0.000000000 | 0 | 8 |
| 192 | 0.000000000 | 0 | 6 |
| 301 | 0.000349454 | 1 | 4 |
| 62 | 0.001642225 | 2 | 4 |
| 180 | 0.000000000 | 0 | 3 |
| 24 | 0.000000000 | 0 | 6 |
| 57 | 0.000000000 | 0 | 4 |
| 21 | 0.000000000 | 0 | 6 |
| 292 | 0.000541395 | 1 | 5 |
| 314 | 0.000345489 | 2 | 4 |
| 4 | 0.000000000 | 0 | 2 |

## What was paid

The 16 count files total 1,947,871 bytes and consumed 254,283,776 source bytes during the first write. The 16 matched exact files total 1,443,471 bytes for 74 rows, from 44,698,320 source bytes examined. One literal row fits the prespecified 512-KiB cap in every block. None fits the actual count file's size. The common historical token table is 1,185,812 bytes.

Retrieving the teacher used 128 successful range requests for 254,283,776 bytes. Seven weights were resident. The new i1 object cost 2,708,805,056 successfully transferred model bytes; an interruption is itemized in [the transfer log](TRANSFER.md). Eight models produced 128 held-out forwards and 4,068,491,264 bytes of candidate arrays. Measured decode time summed to 2239.9 wall seconds and 8779.6 CPU seconds. The separate i1 calibration forward is charged in costs.json. A public lookup required no new local model or teacher access.

The actual four-block workload returned choices for three April pairs, followed by a distinct October menu. Both services requested 1,144,263,168 candidate-array bytes in 36 opens per two sessions. The count service requested 706,976 teacher-cache bytes; the exact service requested 127,141,888 native bytes. In four counterbalanced warm repetitions, the median exact-minus-certified wall difference was -23.557 seconds and the median CPU difference was -23.133 seconds. The four individual wall differences were -23.287, -23.692, -25.849, -23.422. Positive differences favor the count service. The source consolidation and warmup are itemized separately in timing.json.

From a common existing literal source, one complete comparison costs 254,283,776 literal bytes versus 258,179,518 count-build-and-read bytes. The simple K-complete-read payload calculation first favors preparing a count record at K=2. This calculation assumes fresh scoring requests. Fixed identical requests can cache the score answers themselves.

These requests replay historical maker menus on withheld parts of one teacher corpus. The two stages of uncertainty concern the independent writer coins for the prespecified menus, and the sample of eligible WikiText blocks. Neither counts individual positions, menus sharing a block, nor customers as independent draws.

The two-session median wall times were 28.677 s for the certified buyer and 4.915 s for exact native scoring. The corresponding process CPU medians were 28.000 s and 4.727 s.
