# A total-mass certificate for the 16-bit Qwen Rom/static decision

On 24 articles and 96 positions, the released full-word teacher file contains 47,678,252 bytes. Under each of the two audited producer implementations, the outward mean interval for $\mathrm{KL}(\mathrm{Rom})-\mathrm{KL}(\mathrm{Static})$ is $[-0.000077904378,\ 0.000679773261]$ nat per position. Thus Static's worst excess over Rom is at most $0.000077904378$, below $\gamma=0.0001$. The strict ranking is genuinely ambiguous. Two compatible teachers attain gaps of opposite sign, and the negative witness places Static's worst excess at least $0.000059485205664$. This is a retrospective strengthening on the frozen two-file budget. [Physical witnesses](../WITNESS.md) · [96-row two-header receipt](evidence/ucrt-header-reader.json)

| Information bought | Rom minus Static, outward interval | Teacher bytes | Reader CPU / wall seconds |
|---|---|---:|---:|
| Native 16-bit file, both header fields and audited producer | $[-0.000077904378,\ 0.000679773261]$ | 47,678,252 | 24.55 / 27.52 |
| Native 16-bit file and newly produced total-mass endpoints | $[-0.000063449783,\ 0.000670274301]$ | 47,679,068 | 23.92 / 25.87 |

Each current query reads the [minimal public descriptor](fullword-inputs.json) and two binary32 candidate arrays in addition to its purchased teacher bytes. The 32-byte tag in the paid file header is compared as an opaque byte string. The reader does not open its preimage. The descriptor lists the common article order, shape, candidate hashes and the hash of the already purchased full-word file. The compatibility claim ranges over finite logit arrays yielding the same paid bytes. It makes no claim that an alternative array was produced by the same named neural network. Each candidate file is 95,355,008 bytes. The second row uses an additional candidate-independent teacher record produced after the original dense reveal, at a cost of 7.47 CPU s and 8.62 wall s. The query for this row uses the scale and quantization words plus the new endpoints. Its proof needs no accuracy contract for the writer's exponential or logarithm. [Producer receipt](evidence/writer.json) · [Sidecar reader](evidence/supplemental-reader.json)

## The second header constrains the total

Let $z_i$ be the finite binary32 logits, $M=\max_i z_i$, $b=\max(\min_i z_i,\operatorname{RN}_{32}(M-16))$, $\Delta=M-b$, $A=\operatorname{RN}_{32}(\Delta)$, and
\[
T=\sum_i e^{z_i-M},\qquad w_i=e^{z_i-b-16},\qquad W=\sum_iw_i=e^{\Delta-16}T .
\]
Here $\operatorname{RN}$ denotes round-to-nearest, ties-to-even. For $t_i=\operatorname{RN}_{32}(z_i-M)$, the producer computes $\widehat T$ by summing the binary32 exponential outputs in binary64, $q=\operatorname{RN}_{32}(\mathrm{log}(\widehat T))$ and the second stored word $h=\operatorname{RN}_{32}(-A-q)$. The first word is $s=\operatorname{RN}_{32}(A/65535)$. The reader admits $2^{-30}\le s\le32/65535$, $|h|\le64$, vocabulary size $V\le2^{24}$, finite candidates and the scaling domain checked by the weight boxes. Out-of-domain rows require a different interval. [Native encoder](../../native_intervals.py) · [Peak and code constraints](../../max_condition/README.md)

Assume exponential relative error at most $\epsilon$ for binary32 $-64\le t\le0$, and outputs in $[0,2^{-80}]$ for $t<-64$, including $-\infty$. The addition error in a computed nonnegative sum is at most $g=V2^{-53}/(1-V2^{-53})$ relative, for either left-to-right addition or a binary reduction with at most $V$ additions along any path. For the near values, $|t_i-(z_i-M)|\le u=2^{-18}$ from the binary32 rounding cells, including the boundary at $-64$. Exponentiating changes a term by at most a factor $1/(1-u)$. For the far values, the true unrounded argument satisfies $z_i-M<-64$, and its exponential is below $2^{-92}$. Since $T\ge1$,
\[
 \rho=\frac{\epsilon+u}{1-u}+V2^{-79},\qquad
 \delta=\rho+g+\rho g,\qquad
 |\log(\widehat T/T)|\le \frac{\delta}{1-\delta}.
\]
For the contracts tabulated here $\widehat T\in[0.9,2^{25}]$ follows from $1\le T\le V$. Write $\eta$ for the absolute error of the binary64 logarithm on that interval. Its result rounds to binary32 with absolute error at most $2^{-20}$. The scale check bounds $A$ below 33, so $|\Delta-A|\le2^{-18}$. The stored bound $|h|\le64$ gives $|h+A+q|\le2^{-18}$, including rounding to either endpoint. Consequently
\[
 |\log W+16+h|\le E,\qquad
 E=\frac{\delta}{1-\delta}+\eta+2^{-20}+2\cdot2^{-18}.
\]
The checker rounds the radius up, encloses $\exp(-16-h\pm E)$ using the verified exponential with $2^{-43}$ relative padding and rounds both endpoints outward. With $\epsilon=6\cdot10^{-6}$ and $\eta=10^{-7}$, the computed radius is $1.8497927454\cdot10^{-5}$. Holding $\eta=10^{-6}$ fixed, $\epsilon=3\cdot10^{-5}$ gives a Static ceiling $0.000097000031$, and $\epsilon=4\cdot10^{-5}$ gives $0.000104576428$. The second contract leaves the decision unresolved. [Sensitivity sweep](evidence/header-conditional.json)

## Two producer implementations

**Scalar C++ on the measured Windows host.** The unchanged b13032 row function was compiled for x64 Windows and linked to UCRT. Its original two headers and every full word matched the released NumPy writer on all 96 original Qwen rows. The header proof for *every compatible row* instead uses the pinned elementary-function behavior below. [Recompiled writer and row checks](../../orbits/UPSTREAM.md)

1. The finite scan calls the actual UCRT `expf` export on both zeros, all negative finite binary32 values and negative infinity. Its 2,139,095,042 calls had zero failures. For $u=|t|\le64$, let $j=\lfloor2^{19}u\rfloor$, constructed by exact binary64 scaling and truncation. The reference is the product of two verified table entries for $\exp(-\lfloor j/1024\rfloor/512)$ and $\exp(-(j\bmod1024)/524288)$, each relatively accurate to $2^{-46}$. Product rounding and the scan's final division give less than $2^{-44}$ relative error jointly. The measured rounded ratio lies in $[1-2^{-18},1+2^{-18}]$ at every near point. The distance from the real argument to its grid point is below $2^{-19}$. Combining these errors gives relative error below $6\cdot10^{-6}$. Every far call returned a value between zero and $2^{-80}$. [Machine receipt](evidence/ucrt-expf.json) · [Exhaustive scanner](audit_expf.py)
2. The scalar binary64 `log` export and its actual FMA dispatch were checked against the pinned machine instructions, polynomial coefficients and all 257 table entries, over the entire positive binary64 domain $[0.9,2^{25}]$. The absolute upper bound is below $10^{-7}$. [Logarithm proof and pinned dispatch](UCRT-LOG.md)

**Published NumPy 2.2.6 on the measured host.** The original writer uses `np.exp` on a disjoint contiguous binary32 row of length 248,320, reduces its outputs in binary64 and calls `np.log` on the scalar sum. The NumPy audit verifies the actual extension hash, ufunc resolution, scalar logarithm call and loaded import. Its `double_log` loop at RVA `0x311fb0` loads one scalar per iteration, calls the stub at `0x32aade` and stores its result. The import slot `0x32b420` resolves to the same UCRT `log` export at RVA `0xa8c60`. The contiguous float32 exponential instead takes NumPy's AVX2 loop at `0x312ae0`. The exhaustive length-matched ufunc scan checked all 2,139,095,041 negative-sign patterns in each of the eight lane positions, plus positive zero, with the same near/far contracts and zero failures.

For completeness, the possible dependence on other lanes is resolved by the pinned AVX2 code. From `0x312e41` through `0x312fb9` arithmetic, comparisons, blends and integer shifts act lane by lane. The one input-dependent branch before storing the result tests an eight-lane subnormal mask at `0x312f19–0x312f29`. For an unmasked lane the long path replaces its integral exponent $q$ by $\max(q,q_{\min})=q$ and selects the ordinary bit-scaled value at `0x312f69`, equal to the fast path at `0x312f71–0x312f7e`. A masked lane necessarily enters the long path. The final across-lane status checks occur after all stores. The loop reloads its polynomial constants for the next vector and carries only accumulated exception flags across iterations. This establishes the lane-independence needed to extend the finite scan to arbitrary compatible rows of this width. Both audited implementations use the recorded round-to-nearest floating environment. Other binaries or execution paths can use the error-contract result if independently justified. [NumPy machine receipt](evidence/numpy-math.json) · [Binding and finite scan](audit_numpy.py)

## Optimization at a bounded total

For each possible maximum index, the native words give bounds $\ell_i\le w_i\le u_i$ with a positive lower bound on the total. We intersect the total with the physical extrema $\sum\ell_i,\sum u_i$. Write the resulting interval as $[L,U]$. For a contrast $d_i=z_i^{\mathrm{Static}}-z_i^{\mathrm{Rom}}$, the desired row gap is $d\cdot w/\sum w_i$ plus the two candidates' certified log-partition difference. For every price $k$, put
\[
 H(k)=\sum_i\max\{\ell_i(d_i-k),u_i(d_i-k)\}.
\]
Then the normalized contrast is at most $k+H(k)/L$ if $H(k)\ge0$, and at most $k+H(k)/U$ otherwise. At a fixed total $x$, filling $u_i-\ell_i$ in decreasing order of $d_i$ maximizes the numerator by a pairwise exchange. The optimized numerator is affine between successive cumulative capacities. Its ratio to $x$ therefore has derivative of constant sign on each piece, and its slope changes from positive to negative at most once. In real arithmetic three prices suffice for the constrained optimum. Use the marginal prices of the pieces containing $L,U$ and the attained unconstrained normalized optimum. If the constrained maximum is at an endpoint, the corresponding marginal price yields equality in the bound. An interior maximum occurs at the unconstrained optimum, where $H(k)=0$. Apply the same rule to $-d$ and take the outer union over eligible maximum indices.

The implementation uses approximate binary64 prefix sums to choose those trial prices. Soundness holds for every price. It recomputes $H$ by a balanced sum of depth at most 24 and adds $2^{-40}(\|d\|_\infty+|k|+1)\sum u_i$ using an outward upper bound for $\sum u_i$. A binary64 subtraction and multiplication per term and at most 24 additions along any path contribute less than $2^{-46}(\|d\|_\infty+|k|+1)\sum u_i$. The margin also covers calculation of the guard. It covers cancellation of positive and negative residual terms. Directed rounding on the division and addition then gives an upper bound with either residual sign. The final mean encloses an exact sum of 96 stored binary64 row endpoints. The compact verifier enumerates rational vertices for 450 small optimization directions, including tied and negative contrasts, fixed total mass and degenerate coordinates. [Certificate implementation](normalizer.py) · [Read-only verifier](verify.py)

## Additional 816-byte record

The producer computes each $W$ using the original binary32 teacher row, the same floor rule, the checked table-and-polynomial exponential and a balanced binary64 reduction. For finite $|z_i|\le4096$ the two binary64 subtractions in $x_i=z_i-b-16$ introduce less than $2^{-38}$ absolute error. An evaluated $x_i<-64$ contributes zero to the lower sum and at most $2^{-92}$ to the upper sum. Evaluated terms in $[-64,64]$ use the $2^{-46}$ relative exponential approximation. A $2^{-36}$ relative outward guard covers both argument rounding and all other near-term and reduction errors. Finally each endpoint is rounded outwards to binary32. The Qwen rows had zero terms below $-64$. The synthetic cases exercise the discarded-tail branch. [Validated exponential](../../../../../experiments/verified_storage.py)

The little-endian 48-byte header contains the eight bytes `TMASSv1\0`, two uint32 fields for rows and vocabulary size, and the 32-byte SHA-256 of the original native file. The payload contains 96 pairs of binary32 endpoints, exactly 768 bytes. Its SHA-256 is `2418700e83b20577ba8ce73b80e27235bd6ca8b381c4e039c6e78f05f0110427`. The sidecar bounds one total per row, independently of candidate identity. [Physical record](evidence/qwen16-total.bin)

## First adequate width among 4, 6, 8, 12 and 16 bits

For the two-file Rom/Static budget, 16 bits is the first uniform width in the tested menu at which a reader can guarantee an action within $0.0001$ nat per position. At 12 bits the packet-only reader buys exactly 35,758,892 bytes. It reads the 44-byte progressive header, both binary32 fields from all 96 rows, and the four successive 4-, 2-, 2- and 4-bit blocks. Its outward universal interval is $[-0.000542564626,\ 0.001054837823]$ for Rom minus Static. The online query opens two candidate arrays, the truncated progressive file, and a [public descriptor](prefix12-inputs.json) containing the article order, candidate hashes and commitments already determined by the visible prefix. It needs no original metadata file, producer manifest, historical predictions, teacher array or full-word file. The byte count measures the purchased teacher representation; the descriptor and two common candidates are separate. The physical prefix hash is `4ed99bd2b9f9f1500430353854a3ce9755f35662755632368eda9613ad4bc7d4`. [12-bit reader](prefix12.py) · [Paid-prefix receipt](evidence/prefix12-reader.json)

| Actual teacher producing the same paid 12-bit bytes | Rom minus Static, outward interval | Action exceeding tolerance |
|---|---|---|
| Original, source binary32 logits | $[+0.000314704614644,\ +0.000314704617102]$ | Rom |
| Constructed, finite binary32 logits | $[-0.000527567766519,\ -0.000527567761978]$ | Static |

To construct the second teacher offline, each visible 12-bit cell admits 16 consecutive full-word codes. For every token we find the first and last binary32 logit in this combined cell using the fixed source floor and peak. We fix one allowed maximum at the source peak, start at the lower endpoints, and transfer weight to tokens in increasing order of the candidate logit contrast until the source's total mass is reached. The interpolated token rounds to binary32. Each row's first proposal was accepted by both the published NumPy encoder and the compiled b13032 C++ encoder. Both complete binary32 headers and every purchased high code matched in 96/96 positions for both teachers. Packing the resulting headers and all four ordered bit blocks reproduced the SHA-256 of the actual released prefix. The hidden low four bits are free. The smaller menu observations are prefixes of these identical bytes, so none can distinguish the two actions either. The result also excludes a randomized recommendation with worst-case expected regret at most the tolerance. Its probability $p$ of choosing Rom is the same for the two identical inputs. With $A$ the lower endpoint of the positive source gap and $B$ the negated upper endpoint of the negative witness gap, its worst expected regret is at least $\max(pA,(1-p)B)\ge AB/(A+B)>0.000197119$, or $1.97119\gamma$. The proof concerns uniform-width observations with common candidates and descriptor. An independent raw-teacher identity oracle or a nonuniform acquisition policy defines a different information model. [Witness generator](prefix12_witness.py) · [96 paired witnesses](evidence/prefix12-witness.json)

The [restricted query replay](verify_contract.py) creates two separate input directories, each with only the purchased file and the common candidate arrays; the supplemental query also receives its 816-byte record. Both run without access through their input directories to producer metadata, the teacher array, or the other query's unpaid records. The [receipt](evidence/fullword-contract.json) binds the earlier and current output SHA-256 values. Every row interval, outward mean, action, byte count and input data hash matched the archived outputs. The explicit `--meta` option remains available to replay older command lines. No regular query requires the producer manifest.

## Replay

From the repository root, run `python -B research/prospective-audit/native/fullword/normalizer/verify.py` for portable read-only checks of the committed records. To regenerate the finite audits on the recorded Windows binaries and to repeat the producer/reader from the external archives, use a fresh output directory. Set `$zig` to the pinned Zig 0.13.0 executable.

```powershell
$n = 'research/prospective-audit/native/fullword/normalizer'
$q = '../qwen-stress'
$out = Join-Path $env:TEMP ('qwen-mass-' + [guid]::NewGuid())
New-Item -Type Directory $out | Out-Null
python -B "$n/audit_expf.py" --zig $zig --output "$out/ucrt-expf.json"
python -B "$n/audit_numpy.py" --output "$out/numpy-math.json"
python -B "$n/ucrt_log.py"
python -B "$n/normalizer.py" write --teacher "$q/capture/teacher.npy" --manifest "$q/native/packet-manifest.json" --packet "$q/native/cell-0.u16" --sidecar "$out/mass.bin" --receipt "$out/writer.json"
$inputArgs = @('--candidates',"$q/capture",'--packet',"$q/native/cell-0.u16")
python -B "$n/normalizer.py" read @inputArgs --error 0.000006 0.0000001 --receipt "$out/two-headers.json"
python -B "$n/normalizer.py" read @inputArgs --sidecar "$out/mass.bin" --receipt "$out/sidecar-reader.json"
python -B "$n/verify_contract.py" --work $q --receipt "$out/fullword-contract.json"
python -B "$n/prefix12.py" --work $q --output "$out/prefix12-reader.json"
python -B "$n/prefix12_witness.py" --work $q --source ../native-cache/upstream-perplexity.cpp --zig $zig --output "$out/prefix12-witness.json"
```

