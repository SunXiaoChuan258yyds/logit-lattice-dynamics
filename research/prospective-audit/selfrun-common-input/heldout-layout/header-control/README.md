# Both native header fields on the held-out projection menus

After the projection results were known, we applied the existing census two-header reader to the same files. On the 336 menus it released 307 with native eight-bit codes, 336 with mixed bitmap under the common-offset kernel, and 336 with mixed bitmap under the AVX2 contract. The registered original AVX2 comparison remains 328 pure to 330 mixed. This follow-up changes the decoding of an already purchased field, at the same byte price.

Each triplet below is the number of certified menus with the original reader, the new reader without the native total-mass band, and the new reader with that band. Each cell contains 84 triples of the same nine candidate files.

| Family and text | Pure bitmap, offset / AVX2 | Native 8 | Mixed bitmap, offset | Mixed bitmap, AVX2 |
| --- | ---: | ---: | ---: | ---: |
| LFM2-350M, CPython | 84 / 84 | 84 / 84 / 84 | 84 / 84 / 84 | 84 / 84 / 84 |
| LFM2-350M, RFC | 76 / 76 | 76 / 76 / 76 | 77 / 77 / 84 | 84 / 84 / 84 |
| SmolLM2-360M, CPython | 84 / 84 | 57 / 57 / 63 | 76 / 76 / 84 | 78 / 78 / 84 |
| SmolLM2-360M, RFC | 84 / 84 | 82 / 82 / 84 | 84 / 84 / 84 | 84 / 84 / 84 |
| Total | 328 / 328 | 299 / 299 / 307 | 321 / 321 / 336 | 330 / 330 / 336 |

Removing only the constraint on total weight from the second native scalar reproduced every original menu's entire eligible-action set for these three readers. Restoring it added 8 native, 15 mixed-offset and 6 mixed-AVX2 releases, with zero losses in each comparison. The original aggregate bound remains available to the same reader and is intersected with its new bound.

| Reader versus pure bitmap | Shared | Only this reader | Only pure | Neither |
| --- | ---: | ---: | ---: | ---: |
| Native 8, no mass, versus either pure mode | 299 | 0 | 29 | 8 |
| Native 8, both fields, versus either pure mode | 307 | 0 | 21 | 8 |
| Mixed offset, no mass, versus pure offset | 320 | 1 | 8 | 7 |
| Mixed offset, both fields, versus pure offset | 328 | 8 | 0 | 0 |
| Mixed AVX2, no mass, versus pure AVX2 | 322 | 8 | 6 | 0 |
| Mixed AVX2, both fields, versus pure AVX2 | 328 | 8 | 0 | 0 |

All eight two-header mixed-only menus occurred on LFM–RFC. The seven LFM–RFC menus gained by restoring mass under the offset contract shared the pair ddd/dug. Its signed mixed upper bound fell from +0.0009011311 to −0.0000676741 nat/position. The six Smol–CPython menus gained by restoring mass under AVX2 shared dgu/dug; its upper bound fell from +0.0001081230 to −0.0000204109. These menus reuse rivals and numerical contrasts.

## Evidence and replay

The protocol commit is `e514dbbf535bcc5e90965e52425468f74c861b5c`, after the original reveal `7de52505dbc8a02a4750e110d63bbf78da33e964`. A fresh build from the pinned scalar producer source reproduced all 24 physical native documents (48 rows). The source, compiled-row DLL, Windows UCRT and compilation mode matched the sealed producer. The mixed bitmap held both native header floats bitwise and the corresponding high native nibbles on every row. All 48 rows met the native domain and peak checks. On each, the separately checked true mass lay inside the paid header interval. The smallest absolute mass margin was 0.0000177257 in the clipped-floor units. The Torch CPU build, qeval source, AVX2 capability and writer-thread count matched. All results involving the native mass use the published elementary-function assumptions for the pinned scalar implementation. The AVX2 results additionally use the registered sparse-kernel assumptions.

All 10,368 per-row intervals (48 rows × 36 file pairs × 3 readers × 2 ablation settings) and all 864 final panel intervals enclosed the independent dense evidence. Every eligible file was within 0.0001 nat/position of its menu's dense winner. No row needed a fallback. The stored records contain the row bounds, the mass and peak checks, dense reference rows reproducing the original reveal hashes, packet receipts and source bindings. The summary includes each individual menu in either direction of every set difference.

- `python -I -B portable.py` reconstructs the original locked forecast and reveal tables using the Python standard library. `original_menu_rows()` returns 336 rows with family, panel, menu, names, dense winner, all 12 eligibility lists, seven point picks and seven material-error flags. An optional argument locates the original forecast/reveal directory.
- `python -I -B replay.py` verifies the stored endpoints and regenerates the four-cell supplement, then compares the complete result with [summary.json](summary.json). `header_menu_rows()` returns 336 rows and the numeric checks. No model weights, external arrays, Torch or NumPy are needed for either portable replay.
- From the checkout root, run the sibling qeval environment's Python on `compute.py lfm350` and `compute.py smol360` for physical replay on the pinned Windows build. The original external files must occupy their manifest paths. An existing per-family compressed result must match byte-for-byte on replay.
