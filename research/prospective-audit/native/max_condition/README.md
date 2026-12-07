# Maximum-conditioned support for b13032 cache prefixes

This additional reader was built after the prospective comparisons and the seven-token construction were known. It takes only the visible high codes and stored binary32 scale, then certifies an arbitrary aligned finite binary32 candidate pair. Its per-row interface is `PeakBox(scale, high_codes, bits).pair(a, b)`. Prefix depths from one through sixteen are accepted. The cumulative RBP1 file reader uses the published 4, 6, 8, 12 and 16 bit menu. The original preregistered reader and receipts remain the comparator. The row maximum must be among the all-ones prefixes and every weight is at most the selected maximum. All possible maximizers are included, with one linear scan per residual. The second row header is carried on the wire. This bound uses the scale and code fields. [Proof](certificate.tex) · [General support implementation](peak_support.py)

For a byte buffer carrying the two row-header floats, use `certify_packed_row(row, bits, a, b)`. At 16 bits this consumes the original little-endian b13032 row including its odd-vocabulary padding. At lower widths it consumes exactly the MSB-first fixed-width representation of the visible codes. The staged RBP1 container uses separately packed increments, which `score.py` combines before calling the same support routine. All 16 fixed widths were cross-checked on every seven-token fixture.

The scalar interface promotes a NumPy binary32 scale to binary64 before evaluating the peak exponents. Under NumPy 2.2.6 the previous scalar path gave an upper gap of −0.31174995144952616 on the valid three-token row `4000003597fe8dbf0000d204ffff0000`. Its dense gap is −0.311749880235961736 and the corrected upper bound is −0.31174986422552203. The previous path also raised an error at the supported lower scale of `2**-30`. The regression checks both rows against 80-digit calculations with each interface called first on an empty cache. Their four binary64 endpoints retain the original byte-reader SHA-256 `38a68b40cf22d8b977cff1160c5c302bfe055afa4ae8a40af10577395a0912a0` (lower then upper for each row, little endian). Rerunning the seven-token, Pythia and Granite checks reproduced all three archived JSON files byte for byte.

## Seven-token inputs

We repacked the five output rows of the compiled upstream scalar b13032 writer into the same per-row byte-aligned RBP1 sections used for the two real families. All 24 documents share four identical positions. The file header and four-bit rows cost 1,196 bytes up front, comprising 44 file-header bytes, 768 row-header bytes and 384 code bytes. The subsequent increments for one document cost 8, 8, 16 and 16 bytes. The public verifier receives candidate logits, row headers and bought sections. Its normal support routine has no knowledge of the witness types, particular logits or donor positions.

| First distinguishing bits in the altered document | Minimum additional bytes | Total including initial packet | Upper signed gap with the other 23 documents at four bits (nat) | Locations checked |
|---:|---:|---:|---:|---:|
| 6 | 8 | 1,204 | −0.1641206991 | 24 |
| 8 | 16 | 1,212 | −0.04784484074 | 24 |
| 12 | 32 | 1,228 | −0.01536459885 | 24 |
| 16 | 48 | 1,244 | −0.0006178961489 | 24 |

Full enumeration by cost using integer numerators of the certified upper endpoints recovered the indicated minimum for all 96 panels. Before that distinguishing purchase the all-original teacher is compatible with every observed reply. Its true signed gap exceeds +0.0001 nat. The 97th panel, containing only original rows, never certified the frozen action, including at 16 bits. Its full-width upper bound was +0.00038066764 nat. Exhausting its four remaining stages on all documents costs 1,152 additional bytes. The data file contains the 97 individual outcomes and the 25 row-level intervals. A separate five-coordinate test enumerated rational vertex ratios with three eligible maxima and four different contrasts. It checked the extremal equality with the true maximum ordering imposed explicitly. [Per-input evidence](evidence/seven.json)

## Post hoc comparison on the four primary cells

Each entry below is the percentage reduction in the sum of the widths of all unordered candidate-pair intervals in the cell, relative to the frozen independent-coordinate bound at the same depth and byte count. There are six candidate pairs per Pythia cell and three per Granite cell. The pair endpoints and the count of possible maxima on each physical row are in the per-family records. Each of the 90 new intervals lies inside its frozen comparator and covers the corresponding directly averaged released dense gap.

| Model and corpus | 4 bits | 6 bits | 8 bits | 12 bits | 16 bits | First sufficient width, old and new |
|---|---:|---:|---:|---:|---:|---:|
| Pythia-160M, GUM | 14.38% | 15.89% | 16.85% | 10.35% | 1.40% | 8 |
| Pythia-160M, SimpleWiki | 19.64% | 20.72% | 20.13% | 9.31% | 0.99% | 8 |
| Granite-4.0-350M, GUM | 16.01% | 20.18% | 18.59% | 6.04% | 0.53% | 6 |
| Granite-4.0-350M, SimpleWiki | 18.79% | 20.57% | 18.38% | 4.86% | 0.39% | 6 |

At six bits the number of strict pair decisions rose from 4/18 to 7/18. The additions comprised two Pythia SimpleWiki pairs and one Granite SimpleWiki pair. At four, eight, twelve and sixteen bits the original and new counts were 0/18, 15/18, 18/18 and 18/18, respectively. The preselected incumbent first passed at the original stopping depth in every cell. For each Pythia cell 2,415,404 initial bytes and 2,414,592 additional bytes reached the first certificate. For each Granite cell 4,817,708 initial bytes and 2,408,448 additional bytes sufficed. These are accumulated plane reads. Each standalone command recomputes all five widths from the saved bytes.

## Reproduction

Run from the checkout root. The seven-token check uses only repository files. Each `score.py` command requires the already-produced candidate outputs and progressive packets for that family. The panel scorer opens only named candidates, metadata, the native prefixes and the optional frozen comparator. It never reads dense teacher logits. The compact evidence check reads the archived endpoints and released per-document scores.

```powershell
$method = 'research/prospective-audit/native/max_condition'
python -B "$method/seven.py" --output "$method/evidence/seven.json"
foreach ($spec in @(@('pythia-160m','50304'),@('granite-4.0-350m','100352'))) {
  $family,$vocab = $spec
  $capture = "../prospective-captures/$family"
  $packets = "../prospective-native/$family-$vocab"
  $frozen = "research/prospective-audit/native/predictions/$family-$vocab"
  python -B "$method/score.py" --meta "$capture/meta.json" --candidates $capture --packets $packets --frozen $frozen --output "$method/evidence/$family.json"
}
python -B "$method/verify_evidence.py"
```
