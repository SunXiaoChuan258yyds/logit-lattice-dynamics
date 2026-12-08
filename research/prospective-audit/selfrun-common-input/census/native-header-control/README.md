# Using the normalization header already present in the native and mixed records

At the high byte budget, the native eight-bit, four-bit-plus-indexed-head, and four-bit-plus-bitmap-head records each contain the original eight-byte row header. Its second binary32 number constrains the total weight. The controls below use it on all 468 designed menus, four natural whole-panel decisions and 48 natural document decisions. The two pure sparse layouts have no such field.

| Scope | Menus | Native, previous → both headers | Indexed mixed, offset → with header | Indexed mixed, AVX2 → with header | Bitmap mixed, offset → with header | Bitmap mixed, AVX2 → with header |
|---|---:|---:|---:|---:|---:|---:|
| Smol135 census | 343 | 277 → 286 | 328 → 330 | 330 → 330 | 330 → 337 | 337 → 337 |
| Qwen05 census | 125 | 96 → 100 | 109 → 125 | 121 → 125 | 125 → 125 | 125 → 125 |
| Census total | 468 | 373 → 386 | 437 → 455 | 451 → 455 | 455 → 462 | 462 → 462 |
| Natural panels | 4 | 2 → 2 | 3 → 4 | 3 → 4 | 4 → 4 | 4 → 4 |
| Natural documents | 48 | 40 → 40 | 48 → 48 | 48 → 48 | 48 → 48 | 48 → 48 |

Among the 468 census menus the indexed mixed reader with both headers certifies every menu admitted by the two-header native reader, plus 69. It also certifies every menu admitted by pure indexed AVX2 top-k, plus 24. The bitmap mixed reader with both headers certifies all 386 native admissions and 76 more. The pure bitmap AVX2 reader certifies exactly the same 462 menus. All four regained indexed AVX2 census decisions are Qwen05 decisions. On the second natural Smol135 panel the indexed mixed reader now certifies the early candidate. Eight natural document menus remain unresolved under native. [Per-family counts, gains, losses and unresolved menus](summary.json)

All 144 position rows satisfy the scalar contract in each of the three physical layouts. The standard-library validator checked containment of the archived dense enclosures for 28,080 new position-pair-intervals and all 1,890 final pair intervals at the published scopes. The smallest row endpoint margin was 0.0000000044468087 nat. A separate dense audit enclosed the true total weight using the archived verified exponential and confirmed the peak band on all 144 rows. For the first row of each observed peak multiplicity in each panel/family, the published Appendix G native implementation reproduced both new native endpoints exactly (24 endpoints). [Direct checks](writer-check.json)

The twelve Smol135 documents occupy 1,180,368 bytes in each of the three records. For Qwen05 the native and bitmap mixed records occupy 3,647,184 bytes and the indexed mixed record occupies 3,646,992 bytes. These are the original totals. The six reader processes used 280.45 CPU seconds and their individual elapsed times sum to 287.45 seconds, including candidate/packet validation and computation across all three formats. The two censuses and the natural-panel sequence ran concurrently. These are audit costs; no new time comparison between individual readers was run. Prior buyer timings apply to the implementations they actually measured.

## Comparing the full tolerance range

The minimum certifiable tolerance of a menu is the least worst-case regret bound among its actions, including the zero regret against itself. Each count below uses the two-header mixed bitmap as the focal reader and the pure bitmap at the same byte price and arithmetic contract. Coverage difference counts all focal certifications minus all comparator certifications at the same tolerance. It changes only at the stored threshold values.

| Family and contract | Smaller mixed threshold | Equal | Larger mixed threshold | Minimum / maximum coverage difference over all nonnegative tolerances |
|---|---:|---:|---:|---:|
| Smol135 offset only | 11 | 330 | 2 | 0 / +7 |
| Smol135 AVX2 | 0 | 337 | 6 | −4 / 0 |
| Qwen05 offset only | 0 | 125 | 0 | 0 / 0 |
| Qwen05 AVX2 | 0 | 125 | 0 | 0 / 0 |

At the registered tolerance both bitmap AVX2 layouts certify the same 462 census menus. The pure AVX2 thresholds on the remaining six Smol135 menus are strictly smaller. At tolerance 0.0001602214955691 (rounded for display) the pure reader gains a four-menu lead. Under the offset-only contract the mixed bitmap leads by seven Smol135 menus at tolerance zero and by two at the registered tolerance. Across the four natural panels and 48 natural documents, both bitmap layouts have equal menu thresholds under each contract.

## Removing only the second field

The original mixed reader and the strengthened reader also differ in their explicit treatment of the maximizing token. The separate control keeps the stronger code boxes, shared coordinate system, possible-maximum branches, sparse arithmetic constraints, support solver and original aggregate intersection fixed. It removes only the constraint on total mass derived from the second native field. The total then ranges up to vocabulary size times the upper bound on one maximum weight, subject to the remaining boxes and the mixed record's relative-mass information. The supplement was fixed after the primary result and before its ablation run. [Ablation protocol](ABLATION.md)

| Census reader | Admitted without / with the mass field | Threshold smaller / equal / larger when supplied | Coverage gain over all nonnegative tolerances, min / max |
|---|---:|---:|---:|
| Native | 373 / 386 | 98 / 370 / 0 | 0 / 19 |
| Indexed mixed, offset only | 437 / 455 | 35 / 433 / 0 | 0 / 23 |
| Indexed mixed, AVX2 | 451 / 455 | 17 / 451 / 0 | 0 / 6 |
| Bitmap mixed, offset only | 455 / 462 | 13 / 455 / 0 | 0 / 11 |
| Bitmap mixed, AVX2 | 462 / 462 | 6 / 462 / 0 | 0 / 4 |

For every one of the 520 reported requests, every eligible action in the ablated reader remains eligible when the field is supplied. The six ablation processes used a total of 438.50 CPU seconds; their elapsed times sum to 481.58 seconds. All 28,080 ablated row-pair intervals and 1,890 final scope-pair intervals contain the archived dense enclosures. The published figures include all thresholds, gains, unchanged decisions and losses. [Per-family and per-scope comparisons](ablation-summary.json) · [Per-menu thresholds and eligible actions](menu-thresholds.jsonl.gz)

The second Smol135 natural panel identifies one decision attributable to this field. Its indexed mixed AVX2 threshold falls from 0.0001668284603553 with the field withheld to 0.0000332153451699 with the field supplied. Under offset-only arithmetic it falls from 0.0008162007811738 to the same value. The early candidate then satisfies the registered 0.0001-nat guarantee. All other natural-panel and natural-document decisions at this tolerance are unchanged.

## Reader

For a row of logits $z$, let $M$ be its maximum, $b$ its clipped floor, $w_i=\exp(z_i-b-16)$, $P=\max_i w_i$, and $W=\sum_i w_i$. The second field $h$ gives $|\log W+16+h|\le E$ under the scalar b13032 producer contract. We use the published `header_radius(6e-6,1e-7,V)` and outward `header_mass` endpoints. The scale supplies native code boxes and a peak band $F\le P\le H$. Only tokens in the highest native code group can be maximizers. Each candidate for the maximum defines a branch in which its weight is at least $F$. The native reader evaluates the published box-and-mass support for both signed endpoints and takes the outer union over these branches. [Appendix G proof](../../../native/fullword/normalizer/proof.tex) · [Pinned producer and arithmetic contract](../../../native/fullword/normalizer/README.md)

For each mixed layout, the earlier reader bounds the maximum-relative weights $w_i/P$ in coordinate intervals $[l_i,u_i]$ and their sum in $[L,U]$. In native units these imply $F l_i\le w_i\le H u_i$ and $FL\le W\le HU$. We round the products outward and intersect with the native code intervals and Appendix G's interval for $W$. A maximum branch survives whenever its coordinate upper bound can reach $F$. The new support uses every surviving branch. All three readers intersect their resulting scope intervals with the earlier enclosing intervals for the same query. The two mixed arithmetic modes use their earlier offset-only and AVX2 hypotheses, respectively. At tolerance $0.0001$ nat a deterministic action must satisfy the bound against every rival.

The packet reader opens candidate arrays, registered manifests and the three actual paid records. It reads (s,h) directly from the corresponding file and also confirms byte equality of each transplanted eight-byte header and of the native four-bit codes. Each parent packet receipt identifies the scalar b13032 DLL, upstream source and UCRT binary. The guarantee assumes that recorded producer and its audited dispatch. The post-read checks use the dense files separately. An inadmissible row retains the original safe row bound and its reason. The records are retrospective and do not change the original blinded forecasts. The result certifies adequacy where its bound passes; an unresolved decision remains a limitation of this reader.

## Running the control

From the forward checkout, the following commands use the local inputs of the earlier experiments. Supply a fresh output checkout or an empty `records/` directory for the reader, which preserves existing run files. The standard-library replay reads the six small compressed output files and existing compact ledgers in the repository. It can also emit complete per-menu eligible-action lists.

```powershell
$study='research/prospective-audit/selfrun-common-input/census/native-header-control'
$py='../qeval-env/Scripts/python.exe'
foreach ($panel in 'census','panel1','panel2') {
  foreach ($family in 'smol135','qwen05') {
    & $py -B "$study/reader.py" ../selfrun-common-input $panel $family --out "$study/records/$panel-$family.json.gz"
    if ($LASTEXITCODE) {throw "Receiver failed"}
    & $py -B "$study/reader.py" ../selfrun-common-input $panel $family --without-mass-header --out "$study/ablation-records/$panel-$family.json.gz"
    if ($LASTEXITCODE) {throw "Ablated receiver failed"}
  }
}
& $py -I -S "$study/replay.py" --summary "$study/summary.json"
& $py -B "$study/check_writer.py" ../selfrun-common-input --output "$study/writer-check.json"
& $py -I -S "$study/ablation.py" --out "$study/ablation-summary.json" --ledger "$study/menu-thresholds.jsonl.gz"
```

The receiver runs NumPy on one numerical-library thread. Row receipts, newly computed outward pair bounds, original peak counts, surviving peak counts, header bands and CPU and wall seconds are in `records/`. The trace omits the large candidate matrices and full packet payloads. Running `replay.py --ledger <path>` recovers old, new and reference eligible actions for every menu.
