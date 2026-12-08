# Independent audit of the mixed physical record

Both mixed readers enclose all 19,983,360 relative teacher weights and all 240 row totals in the eight available family/panel combinations. All 1,344 archived scope/pair/mode intervals fully contain independently reconstructed outward intervals for the true forward-KL difference. The common-offset statement uses the native writer's rounding specification and the order of the FP32 log-softmax subtractions. The narrower AVX2 statement additionally assumes the numerical kernel contract audited for the sparse reader. [Mixed protocol](PROTOCOL.md) · [Physical reader](mixed_record.py) · [Sparse contract audit](../qeval-certificate/BOUND-AUDIT.md)

## Physical bytes and common coordinate

A row stores eight native header bytes, \(V/2\) native nibble bytes, and \(12K\) retained qeval bytes with \(K=\lfloor V/24\rfloor\). The first 44 bytes of a document bind its type, row count, vocabulary, row map and identity. The format places the \(K\) 64-bit IDs before the \(K\) binary32 log probabilities. For \(n\) rows the file occupies \(44+n(8+V/2+12K)\) bytes. The original eight-bit ceiling is \(44+n(8+V)\). Its unused space is \(n(V\bmod 24)/2\) bytes. Thus the two variable-size payloads divide the per-token budget equally up to the last incomplete 12-byte tuple. At \(V=151936\) and \(65536\), the low-budget qeval file contains one more head entry than fits the mixed allocation. The replay compared every header, nibble plane, ID and probability byte against the authenticated source fields, including that truncation.

Let \(M=\max_i z_i\), \(b\) be the native clipped floor, \(W_i=\exp(z_i-b-16)\), and \(A\le W_*=\exp(M-b-16)\le B\) be the native peak band. Every true maximum has the all-ones native prefix. The last capped upper endpoint returned by the table consequently bounds \(W_*\) from above, and the peak floor bounds it from below. For supported scales \(2^{-30}\le s\le32/65535\), each native weight satisfies \(0\le l_i\le W_i\le h_i\). Hence
\[
 \frac{l_i}{B}\le \frac{W_i}{W_*}
 =\exp(z_i-M)\le\frac{h_i}{A}.
\]
The inequalities require no independence between the numerator and the common denominator. The native floor cancels even for entries below that floor, whose retained-code lower bound is zero. One outward binary64 step after each division encloses its exact value. Intersect these inequalities with the sparse head/tail boxes, which already use \(u_i=\exp(z_i-M)\). For \(S=\sum_i u_i\), the maximum of valid lower sum bounds and the minimum of valid upper sum bounds still enclose the same \(S\). Outside the supported native scale range the code uses the sparse box alone. The resulting box permits extra teachers because separate coordinate divisions relax their common-peak dependence. Its directional dual remains valid throughout this enlarged set. [Native peak proof](../../../native/max_condition/certificate.tex) · [Directional support proof](../qeval-certificate/BOUNDS.md)

## Full replay

The verification binds the teacher, candidates, row order, source packets and mixed bytes to their SHA-256 receipts. It checks each exact binary64 subtraction of a teacher or candidate peak with TwoSum. All observed shifts lie in the certified domain \([-64,0]\). The checker bounds each \(u_i\) using the verified exponential with a \(2^{-44}\) relative enlargement, fixes true maxima at one, and bounds their balanced sum with a \(2^{-43}\) margin. It checks *containment of the whole reference interval* for each coordinate and total in each mixed mode. At the closest lower and upper coordinates it also evaluates the exponential at 80 decimal digits with adjoining Decimal endpoints. The bound specification was already frozen before the post-lock replay. [Independent replay](audit_mixed.py) · [Verified exponential](../../../../../results/storage-interval/README.md)

For the dense KL comparison, put \(g_i=\max_j a_j-a_i\ge0\) for candidate \(a\). Its cross entropy against the actual teacher is
\[
 C_a=\ln\!\left(\sum_i e^{-g_i}\right)+\frac{\sum_i u_i g_i}{S}.
\]
The replay encloses both sums using nonnegative terms, uses opposite sum endpoints in the division, and evaluates logarithmic endpoints with directed Decimal-to-binary64 conversion. The difference \(C_a-C_b\) equals the corresponding forward-KL difference. All candidate endpoint subtractions and scope averages use exact rational arithmetic on their binary64 endpoints. The published scopes are the full panel for each census family, and both full panels and individual documents for natural text and QA. Each scope/pair is counted once for each of the two mixed modes.

The point predictor is separately reconstructed from \(\exp(y_i)\) on the sparse head and an independently evaluated 16-entry native-midpoint table on its complement. For head sum \(h\), divide the head by \(\max(1,h)\) and distribute \(\max(0,1-h)\) to the tail. The largest absolute total-mass discrepancy from one was \(4.45\times10^{-16}\) or less. The largest reconstructed weight-vector \(L^1\) discrepancy from the implementation was below \(3.34\times10^{-16}\), and the largest difference between a reconstructed paired point score and the archived paired score was below \(3.16\times10^{-14}\). These checks concern point-rule reproducibility. The outward dense-reference containment concerns the separate certified rules.

| Data | Files | Rows | Coordinates per mode | Physical bytes | Unused ceiling bytes | Pair intervals checked |
|---|---:|---:|---:|---:|---:|---:|
| Designed Smol135 | 12 | 24 | 1,179,648 | 1,180,368 | 0 | 294 |
| Designed Qwen05 | 12 | 24 | 3,646,464 | 3,646,992 | 192 | 150 |
| Gutenberg panel 1, Smol135 | 12 | 24 | 1,179,648 | 1,180,368 | 0 | 78 |
| Gutenberg panel 1, Qwen05 | 12 | 24 | 3,646,464 | 3,646,992 | 192 | 78 |
| Gutenberg panel 2, Smol135 | 12 | 24 | 1,179,648 | 1,180,368 | 0 | 78 |
| Gutenberg panel 2, Qwen05 | 12 | 24 | 3,646,464 | 3,646,992 | 192 | 78 |
| Publisher QA, Smol360 | 48 | 48 | 2,359,296 | 2,361,792 | 0 | 294 |
| Publisher QA, LFM350 | 48 | 48 | 3,145,728 | 3,147,840 | 384 | 294 |
| **File and arithmetic totals** | **168** | **240** | **19,983,360** | **19,991,712** | **960** | **1,344** |

QA teacher files were first opened by this audit after verifying the common Git seal `1eb95aef504300402142de7ff2e220501d665296` for both mixed forecasts and the pure forecasts. Reproduce a designed or Gutenberg family with `python -B audit_mixed.py --panel census --family smol135`, substituting `panel1`, `panel2`, or `qwen05` as applicable. For QA, use `python -B audit_mixed.py --panel qa --family lfm350 --qa-lock 1eb95aef504300402142de7ff2e220501d665296`, or substitute `smol360`. The original binary captures are required. [Frozen mixed scorer](forecast.py) · [QA forecast writer](qa_forecast.py)

## Exact direction widths and total variation for known mass

On the ideal tail with fixed mass, or any fixed-probability box, subtract the coordinate lower bounds. The adjustable vector satisfies \(0\le x_i\le c_i,\ \sum_i x_i=B\), with \(c_i\ge0\), \(A=\sum_i c_i\), and \(0\le B\le A\). A fixed head and the subtracted lower bounds cancel in every width. For \(I\subseteq\{1,\ldots,n\}\) put \(a_I=\sum_{i\in I} c_i\). Then
\[
  \max x(I)=\min(a_I,B),\qquad
  \min x(I)=\max(0,B-A+a_I),
\]
since the complementary coordinates can absorb up to \(A-a_I\). The interval width is \(\min(a_I,A-a_I,B,A-B)\).

Order a contrast \(d_1\ge\cdots\ge d_n\) and put \(a_j=\sum_{i=1}^j c_i\) in that order. Filling capacities from the beginning attains every prefix maximum simultaneously. Filling from the end attains every prefix minimum simultaneously. Subtracting the two values in
\(\sum_i d_i x_i=d_nB+\sum_{j<n}(d_j-d_{j+1})\sum_{i\le j}x_i\)
gives
\[
  \max d\cdot x-\min d\cdot x
  =\sum_{j=1}^{n-1}(d_j-d_{j+1})\min(a_j,A-a_j,B,A-B).
\]
Any ordering of equal contrasts gives the same result. For total variation, \(\tfrac12\|x-y\|_1=\max_I(x(I)-y(I))\) because the totals agree. Maximizing over \(x,y\) and the finitely many subsets gives
\[
  \operatorname{diam}_{\rm TV}
  =\max_I\min(a_I,A-a_I,B,A-B).
\]
In particular, for \(n\) equal tail caps \(c\), the diameter is \(\min(B,nc-B,\lfloor n/2\rfloor c)\). The subset maximum may be strictly smaller than \(\min(B,A-B)\). For example, caps \((1/6,1/6,4/6)\) and \(B=1/2\) give diameter \(1/3\) with the remaining probability held fixed.

If \(B=0\), \(B=A\), or at most one capacity is positive, the feasible box at that mass is a single point. Otherwise its TV diameter is positive. In the latter case the directional width is positive exactly when \(d_i\) is nonconstant on indices with positive capacity. Indeed \(x_i=Bc_i/A\) is strictly between its bounds at each such coordinate, so a small mass transfer between any two different coefficients gives a strict change. If exact head IDs impose strict inequalities at a deterministic tie boundary, the same widths describe suprema and infima by approximation from the original teacher. For relative weights with a *known* fixed denominator \(s>0\), divide the unnormalized directional width and TV diameter by \(s\). The observed mixed record generally permits a range of denominators and uses fractional optimization.

The independent checker compared both formulas with direct enumeration for 69 small integer-capacity cases, including endpoints, tied and zero capacities, and contrasts of both signs. Every vertex has all but at most one coordinate at a bound; integer capacities and mass make that last coordinate integral as well. The enumeration therefore includes all vertices. The following are floating-point evaluations on the first registered position of Gutenberg panel 1, document 01, for the early-minus-late comparison. The lower \(K\) is the actual mixed allocation and the higher \(K\) the original high-budget qeval allocation. Each calculation here uses **ideal head probabilities** on that width. [Geometry replay](check_tail_geometry.py)

| Family | \(K\) | Hidden mass | TV diameter | Forward-KL contrast width |
|---|---:|---:|---:|---:|
| Smol135 | 2,048 | 0.000047270669 | 0.000047270669 | 0.000090511660 |
| Smol135 | 4,096 | 0.000020232035 | 0.000020232035 | 0.000035085354 |
| Qwen05 | 6,330 | 0.000085561806 | 0.000085561806 | 0.000176941240 |
| Qwen05 | 12,661 | 0.000041691930 | 0.000041691930 | 0.000075589210 |

The prefix formula and the difference of the two direct greedy objectives agreed within \(1.36\times10^{-20}\). The existing ideal reader's outward interval exceeded the corresponding width by \(5.62\times10^{-12}\) to \(6.37\times10^{-12}\). Run `python -B check_tail_geometry.py` to reproduce both checks.

