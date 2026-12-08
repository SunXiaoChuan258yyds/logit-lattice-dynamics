# Mixed records at the eight-bit ceiling

The [registered mixed record](PROTOCOL.md) certified 451 of 468 designed menus under the AVX2 contract. The pure sparse reader certified 431 and the native paired reader certified 373. The mixed record passed the registered five-menu improvement target by gaining 24 Smol releases and losing four Qwen releases against pure sparse. It certified 121 of the 125 Qwen menus, so the registered target of retaining all 125 failed. Its point reader selected the dense KL winner on all 468 menus, including both recorded sparse-point mistakes.

| Scope | Menus | Point choices within tolerance | Mixed offset releases | Mixed AVX2 releases | Pure sparse AVX2 releases | Native paired releases |
|---|---:|---:|---:|---:|---:|---:|
| Designed Smol | 343 | 343 | 328 | 330 | 306 | 277 |
| Designed Qwen | 125 | 125 | 109 | 121 | 125 | 96 |
| Natural panel 1, Smol | 1 | 1 | 1 | 1 | 1 | 1 |
| Natural panel 1, Qwen | 1 | 1 | 1 | 1 | 1 | 0 |
| Natural panel 2, Smol | 1 | 1 | 0 | 0 | 0 | 0 |
| Natural panel 2, Qwen | 1 | 1 | 1 | 1 | 1 | 1 |
| Individual natural passage/family scopes | 48 | 48 | 48 | 48 | 47 | 40 |

The Smol point corrections occur on (04,13,24) and (05,13,24). Both mixed point choices select block 24, the dense winner. Both physical mixed readers abstain on these menus. The four Qwen losses relative to pure sparse all contain blocks 01 and 16, paired with middle block 09, 10, 11 or 12. Pure sparse certified block 01 in each. These are overlapping catalogue menus. For the four natural primary menus the conditional mixed and sparse releases coincide. The one additional passage/family release occurs for Smol on panel 2, document 11. Only the dense-reference comparisons determine whether the points meet the 0.0001-nat-per-position tolerance.

| Mixed AVX2 versus comparator | Both certify | Mixed only | Comparator only | Neither |
|---|---:|---:|---:|---:|
| Designed, pure sparse AVX2 | 427 | 24 | 4 | 13 |
| Designed, native paired | 373 | 78 | 0 | 17 |
| Four natural menus, pure sparse AVX2 | 3 | 0 | 0 | 1 |
| Four natural menus, native paired | 2 | 1 | 0 | 1 |
| Natural passage/family scopes, pure sparse AVX2 | 47 | 1 | 0 | 0 |
| Natural passage/family scopes, native paired | 40 | 8 | 0 | 0 |

A 24-position Smol panel costs 1,180,368 mixed bytes, the native eight-bit ceiling. The pure sparse record uses 1,180,272. The mixed Qwen record costs 3,646,992 bytes, equal to the pure sparse size and 192 bytes below the native ceiling. The head contains respectively 2,048 and 6,330 ID/log-probability pairs. Storage includes the 44-byte envelope for each two-position document. Each menu shares its panel's packet. The designed and natural outcomes above reuse known captures. The separately locked publisher QA evaluation is a prospective transfer with its own denominator.

## Recomputing decisions

The six [archived mixed forecasts](records/) contain all candidate point scores, signed pair intervals, complete eligible-action lists, receipts and the subsets used for the natural passages. Run the following in this directory. Both portable replay commands use the Python standard library. An optional JSON report gives every panel and natural document, the comparison cross-tabs, point disagreements and the candidates gained or lost by the AVX2 certificates.

```powershell
python -I -S -B replay.py
python -I -S -B replay.py --json "$env:TEMP/mixed-scope-checks.json"
python -I -S -B ../../tables.py
```

The replay ranks stored point scores within each menu and computes each action's upper regret against all menu opponents directly from the signed stored interval endpoints. For the designed panels it checks against rational averages of the archived KL enclosures, subtracting opposite endpoints. For natural passages it averages the archived direct pair enclosures. Both mixed intervals fully contain each of 222 designed panel pairs, 12 natural panel pairs and 144 natural passage pairs, for 756 interval checks across the two readers. Every mixed-certified action also passes the dense regret check with the registered numerical guard. Reading the compact records replays the decisions; independent coordinate, normalization, packet framing and point-weight checks from the original binary files use [the physical audit](audit_mixed.py).

## Dependence on the tolerance

For each three-file menu, minimize over choices the largest of zero and the two directed upper bounds against its rivals. The result is the smallest tolerance at which that reader certifies any choice. Comparing those thresholds in the same menu is stronger than comparing aggregate counts at one cutoff. Under the AVX2 contract all 343 Smol thresholds were smaller or equal for mixed than for pure sparse (41 strict). On Qwen all 125 were smaller or equal for pure sparse (four strict). Under the offset contract, the directions persisted with 140 and 16 strict inequalities. In both contracts the within-family preferred record also weakly improved on native on every menu. The resulting choice of format by model family was derived after observing these panels. It certifies 455 of the 468 controlled menus under AVX2 and 449 under the offset contract at the registered tolerance.

Run `python -I -S -B tolerance.py` to reconstruct the complete-threshold comparisons. With Matplotlib installed, `python -B tolerance.py --pdf tolerance.pdf` regenerates the figure. Source data are the native, sparse and mixed full-panel signed interval endpoints. The empirical distributions use every menu exactly once. The abscissa is linear through 0.0001 nat, then logarithmic. The plotted steps represent the closed finite census and have no resampling band.
