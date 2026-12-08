# Compatible teachers for the matched physical qeval packets

The observation comprises 12 two-position SCQ documents, their framing, the released qeval writer, and three fixed candidate logit matrices. A possible teacher supplies an arbitrary finite binary32 logit vector at each of the 24 positions. The alternative teachers in this experiment permute entries strictly below the smallest retained original logit within each row. All retained entries and all raw boundary ties remain fixed. No alternative requires a candidate edit. Realizability by the same frozen decoder weights on the same discrete prompts is an additional constraint beyond this experiment.

The post-reveal [protocol](witness-protocol.md) was locked at `c2a8f665f738f72d62e3b90a6042b4271a6967ac` before the witness search. The original choices and mistakes were already known. The family workers process the initial draw, the second implicated Smol menu and the natural panels belonging to their family before its other menus. Smol completed before the Qwen worker started. Thus the priority stage occurred within each family, while the protocol described a common first stage. The complete finite lists, three shifts, stopping rule and thresholds were fixed throughout.

For every 24-row panel the objective is mean forward KL. An action is excluded when some compatible world certifies its regret above 0.00010001 nat per position, allowing a $10^{-8}$ guard over the 0.0001 tolerance. For three action lower bounds $g_i>0$, place mass $c/g_i$ on the corresponding adverse worlds, where $c=(\sum_i 1/g_i)^{-1}$. Every fixed action has expected regret at least $c$ under that single prior. Every randomized action therefore has worst-world expected regret at least $c$. All prior weights were calculated as exact fractions. A zero menu lower bound indicates that the search left at least one action without a positive regret witness.

## Coverage and the two physical upper bounds

An upper-bound release certifies at least one action from the packet. The last two columns count menus at which that reader abstained and the search gave no deterministic impossibility witness. Both kinds of impossibility count menus on which every rule of the indicated type exceeds the guarded threshold in some compatible world. Conditions of the two upper bounds are in [BOUNDS.md](BOUNDS.md).

| Primary scope | SCQ | Menus | Excluded actions / actions | Deterministic impossible | Randomized impossible | Offset releases | AVX2 releases | Offset unresolved | AVX2 unresolved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Smol designed | 4 | 343 | 690/1,029 | 4 | 4 | 52 | 232 | 287 | 107 |
| Qwen designed | 4 | 125 | 250/375 | 0 | 0 | 109 | 117 | 16 | 8 |
| Smol designed | 8 | 343 | 686/1,029 | 0 | 0 | 209 | 306 | 134 | 37 |
| Qwen designed | 8 | 125 | 250/375 | 0 | 0 | 121 | 125 | 4 | 0 |
| Natural panel 1, Smol | 4 | 1 | 2/3 | 0 | 0 | 0 | 1 | 1 | 0 |
| Natural panel 1, Qwen | 4 | 1 | 2/3 | 0 | 0 | 0 | 1 | 1 | 0 |
| Natural panel 2, Smol | 4 | 1 | 2/3 | 0 | 0 | 0 | 0 | 1 | 1 |
| Natural panel 2, Qwen | 4 | 1 | 2/3 | 0 | 0 | 1 | 1 | 0 | 0 |
| Natural panel 1, Smol | 8 | 1 | 2/3 | 0 | 0 | 1 | 1 | 0 | 0 |
| Natural panel 1, Qwen | 8 | 1 | 2/3 | 0 | 0 | 1 | 1 | 0 | 0 |
| Natural panel 2, Smol | 8 | 1 | 2/3 | 0 | 0 | 0 | 0 | 1 | 1 |
| Natural panel 2, Qwen | 8 | 1 | 2/3 | 0 | 0 | 1 | 1 | 0 | 0 |

Across the 468 designed menus at SCQ4, the conditional AVX2 bound certified 349. The compatible worlds proved impossibility on four of its 119 abstentions, leaving 115 unresolved. At SCQ8 the same upper bound certified 431 and all 37 abstentions remained unresolved. For each natural width it certified three of four and the fourth remained unresolved. On all 940 menu-width observations without an impossibility witness the search gave a zero lower bound for at least one action.

The four SCQ4 designed menus with physical impossibility all reuse one of two middle/late block pairs. The exact adverse worlds, per-action bounds and common-prior weights appear in [witness-summary.json](witness-summary.json). The lower bounds displayed below are truncated down to eight decimal places.

| Smol block starts | Deterministic lower | Randomized lower |
|---|---:|---:|
| 04, 12, 24 | 0.00057564 | 0.00038815 |
| 04, 13, 25 | 0.00080025 | 0.00043931 |
| 05, 12, 24 | 0.00057564 | 0.00036764 |
| 05, 13, 25 | 0.00080025 | 0.00039890 |

The Smol initial menu (04,13,24) and (05,13,24) both selected block 13 by the qeval point rule on the actual teacher and paid 0.000105642 nat per position at either width. For each menu the search excluded its early block and block 13, leaving block 24 without a positive regret witness. The physical AVX2 upper bound on the best fixed action's worst regret was 0.00630657 at SCQ4 and 0.00231358 at SCQ8 (rounded up). The Qwen initial menu (01,08,16) gave a zero lower bound for block 08 at both widths. These three named menus are included in their respective census denominators. Documents, menu overlaps, shared pairs and the two widths do not increase the number of independent purchases.

For the common middle/late pair in both point misses, all 72 attempts at each width to make block 24 lose to block 13 produced different bytes. A post-search field-by-field replay recovered the following mismatches. Ordered IDs include their serialization order. The residual is derived from the stored head logs.

| Writer fields that differed | SCQ4 attempts | SCQ8 attempts |
|---|---:|---:|
| Ordered IDs, head logs and residual | 32 | 57 |
| Head logs and residual only | 40 | 14 |
| Ordered IDs only | 0 | 1 |

## Coverage of the search

The pinned writer is PyTorch 2.6.0+cpu, using one numerical thread on a Windows Intel Core Ultra 9 185H host (16 physical cores, 22 logical processors). The two vocabulary sizes are 49,152 and 151,936. The retained head lengths are 2,048 and 4,096 for Smol, 6,331 and 12,661 for Qwen. The builder checked the 144 original double-row documents, including the 44-byte physical envelopes, and made 288 original row writes. Across both widths it processed 936 directed panel contrasts and 22,464 direction-row positions. The three-shift budget allowed at most 67,392 alternative writes. Every row falling back to the original stayed in its 24-row mean.

| Search cost | Smol | Qwen | Total |
|---|---:|---:|---:|
| Ordered 24-position contrasts | 612 | 324 | 936 |
| Alternative row writes | 43,356 | 23,310 | 66,666 |
| Accepted alternative rows | 659 | 14 | 673 |
| Byte mismatches | 42,697 | 23,296 | 65,993 |
| Row positions falling back to the original | 14,029 | 7,762 | 21,791 |

Every reached proposal passed the binary64 score-increase prefilter. The first byte match stopped the remaining shifts on that row. All Qwen SCQ8 proposals mismatched. The Qwen process completed in 563.52 wall seconds from launch through exit. The historical Smol journal spans 1,303.64 seconds from its creation after initialization to its final direction. Full-process timing for Smol was unavailable. After the search, an independent implementation reproduced the eight distinct support worlds of the four positive menus and all 96 complete two-row packets. That verification used 192 row writes, separately from the 144 diagnostic rewrites of the failed direction above.

## Replay

The complete [Smol](witness-smol135.json) and [Qwen](witness-qwen05.json) directional records contain hash-bound forecasts, teachers, candidates, manifests and documents, plus a row recipe, reconstructed world hash, interval and writer-call count for each direction. Each recipe uses `.` for the original row and `0,1,2` for the three registered destination shifts (0,1,16). The six original [upper-bound archives](upper-bounds/) include interval endpoints as well as release actions. The [cross-check](witness-crosscheck.json) matches every candidate set and interval to the same family, panel and width and reports the actual point regret and physical bounds at primary and positive menus.

Run from a clean checkout root using PowerShell. The first two commands after defining the paths need only Python's standard library. Existing report outputs are checked byte for byte. Supply a new file to `--ledger` to export all 944 per-menu records and exact priors.

```powershell
$cert = 'research/prospective-audit/selfrun-common-input/census/qeval-certificate'
$work = '../selfrun-common-input'
$qsrc = '../prospective-corpus/qeval-source.py'
$pinned = '../qeval-env/Scripts/python.exe'
python -B "$cert/witness-report.py" --json "$cert/witness-summary.json"
python -B "$cert/witness-crosscheck.py" --out "$cert/witness-crosscheck.json"
& $pinned -B "$cert/reemit-positive.py" --work $work --qeval-source $qsrc --out "$cert/witness-positive-replay.json"
& $pinned -B "$cert/inspect-rejections.py" --work $work --qeval-source $qsrc
```

The third command uses the original capture directory and pinned qeval source. It independently constructs the positive menus' support worlds, verifies all 12 complete document byte strings per world and recomputes the realized three-action regrets using binary64 cross-entropies. The formal lower bounds in the records use outward enclosures. The fourth command reproduces the 144 failed writes underlying the field-by-field diagnostic above.

The full experiment used the builder below. A compatible journal resumes completed directions. For a from-scratch search, point `--journal` and `--priority-ready` at fresh paths. The original capture matrices, temporary journals, runtime environment and model weights reside outside the repository. The search performs no model inference.

```powershell
foreach ($family in 'smol135','qwen05') {
    & $pinned -B "$cert/witness-build.py" --work $work --qeval-source $qsrc --family $family --out "$cert/witness-$family.json" --journal "$work/witness-$family.jsonl" --priority-ready "$work/witness-$family-priority.json"
}
```

