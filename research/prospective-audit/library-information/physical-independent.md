# Independent physical review of the Qwen five-file result

This audit concerns the historical Qwen 96-position panel, its original five fixed candidate files, all ten pair queries, and tolerance \(\gamma=1/10000\) nat per position. The reviewer did not construct the published catalogue proofs or select their assignments. The second, separately identified C++ adjustment below was constructed during this audit; the reviewer is its author. Source identity, byte equality and outward score bounds are separate checks. Every teacher alternative is a panel of finite FP32 rows. Independent choices at the 96 positions are allowed; no common checkpoint generating these witnesses is assumed.

## Exact supplementary message counts

The encoder observes the teacher, the known five-file catalogue and the purchased prefix before it learns which pair will be queried. A deterministic message must cover every finite FP32 panel in the corresponding writer's observation cell. The following minima apply both to deterministic readers and to readers allowed to randomize their pair choice under worst-case expected excess loss.

| Purchased code bits | Prefix bytes | NumPy lower | NumPy upper | C++ lower from untouched assignments | C++ lower after two six-bit replacements | C++ upper | Fixed supplementary bits |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 11,920,172 | 120 | 120 | 120 | 120 | 120 | 7 |
| 6 | 17,879,852 | 8 | 8 | 3 | 8 | 8 | 3 |
| 8 | 23,839,532 | 2 | 2 | 2 | 2 | 2 | 1 |
| 12 | 35,758,892 | 2 | 2 | 2 | 2 | 2 | 1 |
| 16 | 47,678,252 | 1 | 1 | 1 | 1 | 1 | 0 |

At four bits the 120 distinct assignments use 2,562 distinct row/option pairs. All re-encode successfully with both writers. The independently certified minimum adjacent gap over the 120 orders exceeds \(0.00586187269017\) nat per position. At six bits all 498 distinct original row/option pairs re-encode with NumPy and all eight order gaps exceed \(0.00025081655028\). Of those 498 pairs, 496 pass C++. At zero-based row 41 with fill direction 7 and row 47 with fill direction 9, each second header disagrees with the output on the real reference row. Every purchased high code and both scales still match. Three of the original eight 96-row assignments pass untouched. Substituting the real reference row for each rejected option makes every assignment writable and leaves six of the eight above the required margin.

The subsequent repair held the catalogue, positions, cache, queries, fill directions and assignments fixed. In each of the two failed rows it tried signed binary perturbations of the original fill parameter in order of increasing magnitude; agreement of the first header, second header and all purchased codes under *both* writers determined acceptance. Row 41 accepted \(-2^{-26}\) on trial 13 and row 47 accepted \(-2^{-25}\) on trial 15. After selecting these rows, we enclosed the changes to all directed pair gaps and propagated the lower endpoints over the original 96-row assignments. The resulting eight orders each have every adjacent gap larger than \(0.00025081644816>2\gamma\). Both original mismatches, every original assignment, the replacement digests and every amended margin are in the detailed receipt. [Physical results](physical-independent-summary.json) · [Original and amended row outcomes](physical-independent-writers.json.gz)

## Why the upper bounds cover both writers

For a finite FP32 row write \(M=\max z_i\), let \(b\) be the writer's clipped floor and put \(w_i=\exp(z_i-b-16)\). At the observed \(s=0.00024414435029029846\) in every row, nearest-even arithmetic in either writer puts \(w_i\) in the native padded coordinate bin. A visible code \(g\) at depth \(d\) permits every integer between \(g2^{16-d}\) and \((g+1)2^{16-d}-1\). A true maximum always gives code 65535 and belongs to the final visible bin. Applying the same inequalities to the whole integer interval supplies the peak-conditioned box for any completion, including arbitrary unseen low bits. The union over the admitted peak anchors therefore gives the common outer bound used at every width. It uses only the native code arithmetic. [Code-bin derivation](../native/certificate.tex) · [Peak-anchor proof](../native/max_condition/certificate.tex)

The two six-bit inequalities and the final Rom/Static sixteen-bit decision also use the second FP32 header \(h\). In the C++ writer the exponential sum uses a sequential binary64 reduction of binary32 outputs; the bound allows up to \(V\) rounding steps along any path and therefore also contains the NumPy reduction. On the pinned C++ scalar/UCRT and NumPy 2.2.6 AVX2 dispatches the exponential's relative error is bounded by \(6\cdot10^{-6}\) on binary32 \([-64,0]\), its output below \(-64\) is bounded by \(2^{-80}\), and the shared UCRT logarithm has absolute error below \(10^{-7}\) on \([0.9,2^{25}]\). These bounds cover the full possible input domains. With \(V=248320\), \(2^{-30}\le s\le32/65535\), and the purchased headers \(h\in[-19.544,-16.00005]\), the native-header lemma yields
\[
 \left|\log\sum_i w_i+16+h\right|\le 0.000018497927453579.
\]
Only the public \(s,h,V\) enter this qualification. A compatible row need not have the same unpublished low-bit codes, teacher logits, actual libm errors, or minimizing index as the reference row. [Two-header proof](../native/fullword/normalizer/proof.tex) · [Scalar expf audit](../native/fullword/normalizer/evidence/ucrt-expf.json) · [NumPy exp audit](../native/fullword/normalizer/evidence/numpy-math.json) · [UCRT log analysis](../native/fullword/normalizer/UCRT-LOG.md)

A second six-bit implementation checks the local UCRT DLL, nearest-even mode and FMA logarithm dispatch, authenticates the 17,879,852-byte prefix and the three required candidate arrays, then reuses the audited coordinate bins, mass enclosure and partition bounds. For each candidate contrast \(d\), peak anchor and trial \(t\) it independently evaluates an outward upper bound \(H\) on \(\sum_i w_i(d_i-t)\) by selecting the appropriate coordinate endpoint. For \(L\le\sum_iw_i\le U\) it adds \(H/L\) when \(H\ge0\) and \(H/U\) otherwise. Its broader rounding allowance even covers a sequential sum of 248,320 terms. It keeps every peak branch, takes the maximum over branches, and accumulates row upper endpoints using exact rationals. Its upper mean bounds are \(-0.0007784930171928532\) for Artemis minus Unsloth and \(-0.003830794833623867\) for Unsloth minus Rom. Thus either pinned writer enforces both strict precedences on its entire observation cell. The script reads 1–4 candidate peak indices per row and uses no teacher file. [Independent upper-bound reader](physical_six_upper.py) · [All 192 row upper bounds](physical-six-upper.json)

## Evidence and bounds

The physical replay verifies all six NPY hashes, the complete native packet, its manifest, the selected progressive-prefix digests and the purchased headers and codes. For each distinct row used by any reported ranking at four or six bits it reconstructs the prescribed permutation or the sealed mass allocation with its recorded direction and perturbation. A fill must match the archived FP32 witness digest. Historical pair-permutation rows used by the assignments are also matched to the separate original orbit digest ledger. The replay compares both binary32 header fields and every purchased high code, first with the original NumPy 2.2.6 writer and then with a fresh build of the unmodified b13032 scalar routine, using the frozen Zig 0.13.0 compiler and Windows UCRT. It checks the floating-point control word. The two writers' complete 16-bit outputs agree on each of the 96 actual reference rows. Consequently their observations on those reference rows agree at every purchased width; that equality need not extend to a proposed replacement.

To check every ranking, the audit directly encloses each candidate cross-entropy \(\log\sum_i e^{a_i}-\sum_i p_i a_i\) from the reconstructed teacher row and the original candidate logits. The original construction used scores relative to one reference file. Here the common teacher entropy cancels only after comparing two separately enclosed cross-entropies. The implementation uses the previously audited softmax and log-partition routine, a balanced sum, the probability-error allowance and an additional \(2^{-35}\) nat arithmetic allowance for finite \(|a_i|<512\) and \(V=248320\). Lower adjacent differences are accumulated as exact rational numbers over 96 positions. Two distinct strict orders disagree on some pair. If every adjacent gap is greater than \(2\gamma\), either deterministic action can incur more than \(2\gamma\) on that two-teacher cell, and the randomized minimax regret exceeds \(\gamma\) as well.

For sufficiency, rerunning the peak-conditioned reader on the five candidate arrays and the original packets reproduced the historical all-pairs bound file byte for byte. At six bits the two additional header-based queries were also regenerated. Their upper endpoints for Artemis minus Unsloth and Unsloth minus Rom are \(-0.0007784963684277357\) and \(-0.0038307987938312796\), each using 17,879,852 prefix bytes. Artemis precedes all four rivals, and Unsloth precedes Rom and Static. These six precedence relations admit eight orders. After Artemis first, either Importance comes next followed by Unsloth and either order of Rom/Static (two possibilities), or Unsloth is second and the other three permute freely (six possibilities). We enumerated topological extensions and projected each onto the queries still exceeding tolerance using rational arithmetic. At four bits all 120 orders are admissible. At eight and twelve bits nine comparisons are settled and the two patterns differ only on Rom/Static. At sixteen bits the raw two-header check gives a Rom-minus-Static interval of \([-0.0000779043776711574,0.0006797732609756994]\); always returning Static for that query costs at most \(0.00007790438\). The two possible strict orders then share a single permissible response pattern.

For the eight- and twelve-bit lower bounds we regenerated the physical twelve-bit witness with both writers, checking all 96 rows and the reconstructed prefix SHA-256. The source gap is in \([0.0003147046146442,0.0003147046171017]\); the alternative is in \([-0.0005275677665189,-0.0005275677619781]\), rounding these displayed intervals outwards. Their two-action mixed regret exceeds \(0.000197119\) nat. The common twelve-bit prefix contains the common eight-bit prefix, so this single physical pair also suffices at eight bits. The one-message lower bound at sixteen bits holds for every nonempty problem.

A fresh full-domain run evaluated 2,139,095,042 scalar UCRT calls and 17,112,760,328 NumPy input/lane pairs. Both returned zero violations. Comparing the replay JSON objects with the sealed receipts gave exact equality on every field other than CPU and wall time. The local UCRT log recheck identified dispatch 3 and reconstructed its coefficient tables directly from the running DLL.

| Evidence | SHA-256 |
|---|---|
| Five-width results and data identities | `ffef8f7acc8f65271f34e93a4d203195e3a9845f75b72eb89abd8c606686bf24` |
| Original and amended witness details | `6178170814888ead594505e7f98c3403c1965f5d6031be4b6af2f7b06efcb3a2` |
| Independent six-bit upper bounds | `41a393c0e4200921e09ed85e1377c9bd557ae4c77974eff975691e71f11a5e85` |
| All-pair peak-conditioned bounds | `c60493e4fa18d420d61d707b93694d6a696fb40ec8b4c676bc86969b85e906fb` |
| Original C++ writer DLL rebuilt for this review | `c98a335ab34b589bcfe23b4f3fc69e8d53bbf97f2ce6846577a6128057d792b1` |
| Complete original native packet | `9889cd54cb737cc26a2d3eb1f896505a20a886474156d9966fc27356f50b19ca` |

## Reproduction

The compact check needs only the Python standard library and the versioned row assignments and evidence. It rebuilds the certified changes to all adjacent margins for the amended rows and authenticates the detailed receipt.

~~~powershell
python -I -B research/prospective-audit/library-information/physical_summary.py
~~~

The physical replay additionally needs the original Qwen capture and packet directory, NumPy 2.2.6, the b13032 source, and the frozen Zig binary on Windows x64 with UCRT. From the checkout root set `$zig` to the compiler and `$out` to a fresh local directory.

~~~powershell
$d = 'research/prospective-audit/library-information'
$n = 'research/prospective-audit/native/fullword/normalizer'
$q = '../qwen-stress'
$src = '../native-cache/upstream-perplexity.cpp'
New-Item -ItemType Directory -Force $out | Out-Null
python -B research/prospective-audit/qwen-stress/maximum_extension.py --capture "$q/capture" --native-packets "$q/native" --base research/prospective-audit/qwen-stress/predictions/predictions.json --output "$out/maximum.json"
python -B "$d/six_bit.py" --raw-root ..
python -B "$d/physical_six_upper.py" --raw-root .. --out "$out/six-upper.json"
python -B "$n/audit_expf.py" --zig $zig --output "$out/ucrt-expf-repeat.json"
python -B "$n/audit_numpy.py" --workers 3 --output "$out/numpy-math-repeat.json"
python -B "$n/prefix12_witness.py" --work $q --source $src --zig $zig --output "$out/prefix12.json"
python -B "$n/normalizer.py" read --candidates "$q/capture" --packet "$q/native/cell-0.u16" --error 0.000006 0.0000001 --receipt "$out/fullword.json"
foreach ($w in 4,6) {
    python -B "$d/physical_independent.py" --raw-root .. --source $src --zig $zig --width $w --out "$out/cross$w.json"
    python -B "$d/writer_repair.py" --raw-root .. --source $src --zig $zig --width $w --original "$out/cross$w.json" --out "$out/amended$w.json"
}
python -B "$d/physical_summary.py" $out --raw-root .. --summary "$out/summary.json" --details "$out/writers.json.gz"
~~~
