# Forward-KL ordering from the llama.cpp b13032 perplexity cache

## Public format and execution

The official Windows CPU tag b13032 points to commit 845648f8a0a74c018feeb2209df046b16cb7522a. The source API at this commit and the tag download returned the same 81,310 bytes, SHA-256 393eebf0974352aa5906aaef5051d1350090492b9102c60c1ce75b1aec65bd24. The release archive SHA-256 is 04c1a3b5716e9b84843325049d6acca03e5a5ade3a8d2345f6e1546f155c1d68. The executable/DLL, input and ground-truth capture hashes are recorded in official-smoke.json. [Upstream source](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/tools/perplexity/perplexity.cpp) · [Official release](https://github.com/ggml-org/llama.cpp/releases/tag/b13032)

The native little-endian header is eight ASCII bytes _logits_, uint32 context length C, int32 vocabulary size V and int32 chunk count N, followed by NC int32 token IDs in original chunk order. With default stride, a chunk stores one row for each zero-based predictor position from floor(C/2) through C−2, inclusive. Its target is the next token. Optional BOS replacement at the beginning of a chunk follows the model vocabulary flag. Each row is a float32 scale s, a float32 minimum log-probability h, then V uint16 codes in vocabulary order and one uint16 padding word if V is odd. The stride is 8+2(V+(V mod 2)) bytes. For row stride S, the file size is 20+4NC+N(C−1−floor(C/2))S. The independent parser requires exact length.

For finite native logits z, let M be their maximum and m the greater of their minimum and the float32-rounded M−16. The writer rounds M−m and divides by 65535 in binary32 to produce s. It evaluates expf on shifted logits, accumulates in binary64, takes the logarithm and stores h as float32-rounded (m−M)−logsum. In the nondegenerate branch each z_i>m is assigned the rounded integer of the binary32 product fl(fl(1/s) fl(z_i−m)). The rounding routine adds 12582912 in binary32 and extracts integer bits, which gives nearest/even over the range used. All z_i≤m map to zero. A zero scale sets every code to zero. The reader reconstructs h+s c_i and keeps only the coordinates for which this **absolute** reconstructed log probability strictly exceeds −16; the retained weights are unnormalized in its reported score. The writer's lower clipping and the reader's additional mask are distinct operations.

Earlier repository experiments compared the reader statistic with dense scores by portable NumPy replay on saved Qwen outputs, including a full-file public comparison. They do not supply an interval for all full teachers consistent with a physical cache. The experiments here use every disclosed code, including those the public reader would drop. The public reader itself continues to report its original statistic.

## A certificate for the dense target

For candidates A,B on the same true vocabulary, the rowwise difference in forward KL is

\[
D(p\Vert q_A)-D(p\Vert q_B)
= \log Z_A-\log Z_B+
\frac{\sum_i w_i(b_i-a_i)}{\sum_i w_i},\qquad
w_i=\exp(z_i-m-16).
\]

The factor exp(−16) is common to the row. This ratio enforces exactly unit probability mass. Every admissible clipped coordinate remains in the denominator and numerator. The interval below uses the authenticated scale and code and discards the minimum-log-probability header's numerical information. It therefore needs no system-libm bound on the writer's expf or log. It also relaxes such additional constraints as the presence of a known maximum and the common header h.

Given the top b bits g of a 16-bit code, put K=2^(16−b), L=gK, U=(g+1)K−1, and η=1/32. For L>0 use

\[
  e^{s(L-1/2-\eta)-16} \le w_i \le e^{s(U+1/2+\eta)-16}.
\]

For L=0 retain the same upper bound and replace the lower endpoint by zero. In particular, a positive coarse prefix is never mistaken for a clipped tail, and a coarse prefix containing zero need not consist only of clipped logits. The endpoints are conservative also at a rounding tie.

**Float32 inversion.** Assume IEEE binary32 round-to-nearest, finite inputs and 2^−30≤s≤32/65535; outside that scale range the generic comparator uses the entire probability simplex. The positive differences which could approach an integer boundary are normal. Write u=2^−24. Since s=fl(fl(M−m)/65535), the largest exact (z_i−m)/s is at most 65535/(1−u)^2. Three rounded operations (subtract, reciprocal, multiply) change this quotient by at most ((1+u)^3−1)·65535/(1−u)^2 < 0.012 < η. The computed product at the maximum is less than 65535.5, so the uint16 cast cannot wrap in the admitted branch. For example, 65535(1+u)^3/(1−u)^2 < 65535.020. A tiny subnormal positive difference or product in the source has error below 2^−90 in code units even if flushed, and gives code zero. Centered differences far below the floor are not used by the writer. The stored scale already accounts for rounding in M−16. Scale zero does **not** license a uniform teacher for arbitrary original FP32 logits.

The pinned DLL uses separate scalar SUBSS/DIVSS/MULSS/ADDSS and packed SUBPS/MULPS/ADDPS for this path. Both normalization division and scale reciprocal use DIVSS. check_machine.py locates the unique function carrying both rounding constants and saves decoded instructions in machine-quantizer.json, with RVA 0x153e0 through 0x15935. The bound assumes nearest rounding on this path. It makes no promise for other rounding modes, nonfinite teachers, materially different downstream builds, or a new producer merely sharing the magic word. An existing file does not authenticate its producer or token semantics; those belong in the measurement manifest.

**Supporting a weighted mean.** Write the coordinate bounds as l_i≤w_i≤u_i and put d_i=b_i−a_i. For any t the maximum of sum_i w_i(d_i−t) over the box fills u_i where d_i≥t and l_i elsewhere; the minimum uses the other assignment. Division by the positive total weight gives the upper or lower endpoint of the normalized mean. The code chooses t by four ratio iterations. A final interval check bounds the residual F and corrects t by at most max(0,F_upper)/sum(l_i) for the upper side and min(0,F_lower)/sum(l_i) for the lower side. This step remains valid independently of convergence. If sum(l_i)=0, use min d_i and max d_i instead. Each position has its own denominator. Average the interval endpoints across the requested finite panel. All upper endpoints for one action below zero against its competitors certify that action; pairwise chains can certify an ordering. An interval containing zero leaves that comparison undecided by this bound. It supplies no adversarial witness or necessary bit budget.

**Endpoint evaluation.** Native scale times the stored dyadic code endpoints and the shift by 16 are exactly representable on the admitted scale range in binary64. The existing validated exponential with relative error below 2^−46 is enlarged by 2^−44 before selecting table bounds. The signed residual uses a balanced binary64 summation tree. For V≤2^24 it has at most 24 additions along a path; rounded subtraction, multiplication and those additions contribute at most 2^−41(max_i|d_i|+|t|+1) sum(u_i) to the absolute residual, including evaluation of this allowance. The denominator uses separate outward margins, and residual, division, offset and endpoint evaluations round outwards. The existing certified_softmax routine encloses log Z for the archived float32 candidates. A further 2^−36 absolute allowance covers rounded FP32-logit differences evaluated in binary64 and partition-offset operations for |a_i|,|b_i|≤4096. See native_intervals.py, the existing experiments/market_score.py and experiments/verified_storage.py. This is a finite-panel numerical certificate independent of document sampling uncertainty.

## Real bytes on known texts

The official Windows executable wrote 59 separate caches for the 59 WikiText articles in the pre-existing SmolLM2 layer-selection panel. Each used C=32, N=1, V=49152, CPU, 4 threads, batch and microbatch 32, no warm-up. The original article was repeated after the evaluated chunk to satisfy the CLI's minimum input length. In every file the first 32 token IDs matched the existing manifest. The protocol here uses the already measured 24-token prefix (native row 7) from every file to compare layer26 versus layer08. This is a retrospective fixed-position subset, with no holdout or population claim. Students' native FP32 arrays are from the prior experiment. The CLI wrote 885 rows total. All 2,899,968 codes, 59 scales and 59 minimum-log-probability headers of the selected rows matched the archived full teacher's source replay. A separate DLL capture matched every code, scale and minimum header of all 15 rows of the first article, and the stock --kl-divergence consumer opened its cache and emitted a self-score. The actual target comparison uses our interval reader. It does not infer true dense ordering from the CLI's rounded KL display.

| Top bits | Sequential bytes read, 59 entire files | Dense-gap enclosure, nat/token |
|---:|---:|---:|
| 4 | 21,765,808 | [−0.007945321, +0.008024525] |
| 6 | 32,640,688 | [−0.002011763, +0.001876016] |
| 8 | 43,515,568 | [−0.000567231, +0.000441687] |
| 12 | 65,265,328 | [−0.000140512, −0.000015781] |
| 16 | 87,015,088 | [−0.000115134, −0.000045419] |

The directly measured gap is −0.0000870831581. The original 59 cache files occupy 87,014,852 bytes. The 12-bit prefixes saved 21,749,524 bytes (about 25.0%) on this full-file sequential transport. A consumer seeking only one known native row in each file can fetch much less: on an uncompressed random-access file it needs the 148-byte original header and a 98,312-byte row per article, or 5,809,140 bytes across these 59 files. The matching random-access test requested only this same position from each progressive file. Its 12-bit prefix read 4,359,392 bytes in 354 contiguous byte ranges. The native files required 5,809,140 bytes in 118 ranges. The difference is 1,449,748 bytes (24.96%). The higher number of ranges may matter on remote storage. The table above measures sequential transport; random-access.json records the separate seek experiment. Candidate outputs, initial teacher inference and the one-time transformation are excluded on both sides. No advertised stock CLI consumes the progressive container directly.

The progressive format LPB1 adds four magic bytes, preserves the complete native header and token section, and stores all native row headers followed by five bit groups over all rows, of widths 4, 2, 2, 4 and 4. Each group is packed in token order, most significant bits first, with byte alignment per row. For odd V the terminal section stores every original native padding word, even if nonzero. With 16 bits all native code words can be reconstructed and the full file restored byte for byte. verify_progressive.py truncated each file at each budget, parsed only those remaining bytes, checked every recovered high code against the original and checked full-file round trips. It also preserved a deliberately nonzero odd-width pad. Other than this local representation, the incoming cache is unmodified b13032 output. The independent single-width LCP1 files in the runner are convenient fixed-rate controls; reading them one after another costs the sum of their lengths. Only LPB1 yields the cumulative read counts in the table.

## Retrospective transfer on the existing full panels

These panels contain nonconsecutive, previously captured model outputs. Each FP32 teacher row was encoded with the source-semantics writer, then serialized; the verifier reopens the row payloads from disk, decodes the actual high bits, and checks containment against the archived full teacher. They omit a native header and token stream because these samples do not form the CLI's consecutive context windows. The Qwen scope is the 248,070 valid IDs of the existing market. No native-perplexity run is claimed for these three full panels.

| Pair (A minus B) | Rows × vocab | Dense gap | First tested width giving sign | Enclosure | Row bytes at that width / 16-bit |
|---|---:|---:|---:|---:|---:|
| Qwen3.5 Artemis vs Unsloth | 168 × 248070 | −0.01223304 | 8 | [−0.02059602, −0.00238839] | 41,677,104 / 83,352,864 |
| LFM2 CPU upgrade-01 vs upgrade-00 | 192 × 65536 | −0.00963208 | 8 | [−0.01828149, −0.00048477] | 12,584,448 / 25,167,360 |
| SmolLM2 layer26 vs layer08 | 236 × 49152 | −0.0001135274 | 12 | [−0.000184393, −0.000044762] | 17,401,696 / 23,201,632 |

The first two 6-bit intervals and the third 8-bit interval contain zero. The largest true mass assigned to exact code zero across rows is about 0.00230, 0.00105 and 0.000653, respectively. The 16-bit bounds retain nonzero width even when code spacing is small. The term “first” denotes this protocol's grid 4,6,8,12,16 and its chosen outward relaxation. The initial coarse choice and these outcomes are retrospective. The comparison is against all-V native coding; 512-ID sparse archives may be much smaller and are addressed by the existing source-specific results.

## Prospective rule suitable for a new market

Before opening any scores, register the candidate identities, identical valid-vocabulary map, measured rows, backend, pair or whole-market action, error threshold and access model. A falsifiable transfer from these three calibration pairs is that a prespecified pair is strictly ordered by 12 bits, and that at least one of two separately locked panels already resolves its prespecified pair at 8 bits. A market-wide prediction is stronger and should have its own outcome. If a public point rule picks a winner, fix that rule before ranking and require every competitor inequality for that winner. Budget is the number of bytes read up to the first successful progressive stage; include all header, padding and token bytes and record 16-bit failure as censored. Compare exact accounting with the fixed 8-,12-,16-bit and random-access native-row baselines. Count abstentions or failure to order as failures of the statistical forecast. The certificate itself is conditional on the writer contract and only makes a directional claim when it excludes the stated threshold. This document does not claim that a future panel was preregistered.

## Reproduction

For the integrated commands see README.md. Verify the full native transport archive with python research/prospective-audit/native/verify_archive.py ARCHIVE. For the portable single-document example, unpack evidence/official-smoke.zip and run python verify.py. evidence/ stores the original native, source-replay and byte-cost receipts. The historical producer, native collector and raw writer-SHA diagnostics are recorded in the outer research workspace under build/market-next/native-cache. The future-family code only requires tracked repository dependencies.
