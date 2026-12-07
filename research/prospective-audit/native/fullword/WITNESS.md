# Full native words admit opposite strict rankings for Rom and static

On the 24 held-out Qwen articles, the same 47,678,252-byte full native file admits a teacher for which Rom is better than static and one for which static is better than Rom. The stronger nonpermutation construction below attains a Rom-minus-static gap between −0.000059485210205 and −0.000059485205664 nat/position. The preceding permutation audit attained a positive gap above +0.0005680648361 on the very same full words. The negative witness gives an attained lower bound of 0.000059485205664 on static's worst excess. It falls short of the prescribed tolerance of 0.0001. A separate upper bound is needed to establish that every compatible teacher makes static adequate.

| Nonpermutation construction | Directed gap, outward enclosure (nat) | Fully matching rows, both writers | Matching trials / tried |
|---|---|---:|---:|
| Redistribute the zero-code group's mass | [−0.000022713905098, −0.000022713900556] | 96 / 96 | 96 / 96 |
| Redistribute mass across all permitted code bins | [−0.000059485210205, −0.000059485205664] | 96 / 96 | 707 / 864 |

## Construction and checks

The original full-word permutation minimum was positive. We kept its original evidence intact. For each row, let $M$ be the original maximum and $b=\operatorname{RN}_{32}(M-16)$. Every measured row was clipped at this floor. The first construction permutes nonzero-code tokens within their original codes to minimize the contrast. It sorts zero-code tokens by increasing static-minus-Rom logit contrast, raises the first tokens to $b$, and allocates a residual to one token. The remaining tokens take a finite logit near $M-100$. It targets the original real exponential mass on the zero-code group. Binary32 logit rounding changes it slightly. Across all 96 rows, independently enclosed absolute changes in log-partition were bounded by $1.574\times10^{-9}$ for that group and $2.665\times10^{-13}$ for the whole row. Exact equality is established for the physical headers and complete code bytes.

The second construction searches the ordered binary32 bit patterns to find the first and last representable logits in each code bin for the fixed $M,b$. The lower limit used for zero is again finite. It pins a token with maximal native code to $M$. Starting with the lower logit of every bin, it fills each available mass interval in increasing order of contrast, with a single residual coordinate. It tries the original partition and eight small relative offsets in the target mass. Of 864 proposals, 708 reproduced the NumPy producer's complete row, 712 reproduced the C++ row, and 707 matched both. The selected teacher includes a jointly matching proposal for each of the 96 rows. Across those rows the independently enclosed absolute change in total log-partition was below $9.537\times10^{-7}$. The achieved value is not assumed to be the global minimum over all compatible teachers.

Every final row reproduces both scale and minimum-log-probability binary32 fields and all 248,320 uint16 words in both the original panel producer and the pinned upstream scalar b13032 source compiled for x64 Windows with UCRT. The input packet and each original native row are checked before constructing alternatives. The file-level header and all row positions are unchanged. Outward signed gap estimates use validated teacher probabilities, candidate log-partition intervals, a balanced binary64 dot product with an explicit error margin, and outward averaging over all 96 positions. Each selected row and ordered teacher tensor has a SHA-256 in [the evidence](mass-witness.json).

The Python and C++ replays authenticate the observed file. A reader can infer impossibility of a strict order from these bytes if it receives no hidden source logits, identity oracle or teacher recomputation. The constructed teachers are finite logit arrays, and no alternate checkpoint is assumed to produce them.

## Reproduction

From the repository root, the first command checks the compact measurements, input bindings and exact rational averages. To regenerate each actual FP32 teacher and check the two producers, run the second command with the pinned `perplexity.cpp`, Zig 0.13.0, and the archived Qwen capture. Use a temporary output path when comparing to the archived JSON.

```powershell
$method = 'research/prospective-audit/native/fullword'
python -B "$method/verify_mass_witness.py"
python -B "$method/redistribute.py" --work ../qwen-stress --source ../native-cache/upstream-perplexity.cpp --zig $zig --verify-rows "$method/mass-witness.json"
python -B "$method/redistribute.py" --work ../qwen-stress --source ../native-cache/upstream-perplexity.cpp --zig $zig --output $temporaryJson
```
