# Identical pure bitmap bytes reverse eight physical deployment choices

All eight LFM2-350M RFC menus that the frozen pure bitmap reader left unresolved admit two finite FP32 teacher panels with identical pure files and different unique best deployment files. Each panel contains the same twelve measured positions in six documents. The six high-budget files total 786,792 bytes. In the authentic world the equal-price mixed bitmap with both native header fields certifies the exact winner on every one of these menus, under either recorded numerical contract. This is a retrospective test. The complete eight-menu population was fixed by the old forecast before the alternative-teacher search. [Protocol](PROTOCOL.md) · [Original forecast](../lfm350-forecast.json)

| Menus | Authentic winner and lead | Alternative winner and lead | Two-world deterministic minimax regret | Two-world randomized minimax regret |
|---|---:|---:|---:|---:|
| Seven containing ddd and dug | ddd, 0.00609069025 | dug, 0.00207648673 | 0.00207648673 | 0.00154854456 |
| gdu, udg, ugd | ugd, 0.00732118561 | udg, 0.00074444382 | 0.00074444382 | 0.00067573293 |

Entries are rounded in nats per position. The seven overlapping menus use the same teacher pair and winner contrast. Their seven third choices are dgu, gdu, ggg, gud, udg, ugd and uuu. The smallest third-choice regret exceeds 0.02420097 in the original world and 0.02134014 in the ddd–dug alternative. The third choice gdu in the eighth menu loses by more than 0.02055624 and 0.01514216 in its two worlds. The receipt gives all nine absolute KL intervals in all three worlds, every menu action, tight outward minimax intervals and exact rational primal/dual strategies. [Verified losses and games](verified.json)

## Which tolerances can a pure record guarantee?

For each menu and format, the threshold is the smallest worst-case regret achievable from its realized record over compatible finite FP32 teacher outputs. Pure lower bounds below use all three physically checked panels. Pure upper bounds use the frozen AVX2 pair intervals under their recorded arithmetic assumptions. Each closed interval in this table was rounded outward.

| Menus | Full pure-cell deterministic threshold | Full pure-cell randomized threshold | Mixed threshold on authentic bytes |
|---|---:|---:|---:|
| The seven ddd/dug menus | [0.00207648672, 0.00231162022] | [0.00156039204, 0.00199556929] | 0 |
| gdu/udg/ugd | [0.00074444381, 0.00090295469] | [0.00067573291, 0.00085279105] | 0 |

Thus for every tolerance from zero through 0.00067573291 all eight authentic mixed records certify a choice while every pure-only lottery has expected regret above tolerance for some compatible teacher. At the registered 0.0001, a randomized rule also has probability at least one half of returning an out-of-tolerance action in one of the two designated worlds, since their acceptable singleton sets are disjoint. The extra world increases the first group's randomized lower bound from 0.00154854455 to 0.00156039204. The mixed signed upper bound on authentic winner minus its strongest alternative is −0.0000676740716 for the seven and −0.00161825157 for the eighth, under both the common-offset and pinned AVX2 calculations with the two native fields. [Full frontier and feasible distributions](frontier.json) · [Frozen header computation](../header-control/README.md)

To obtain the pure upper bounds, let $U_{ij}$ be a certified upper bound on the KL risk of action $i$ minus that of $j$, with $U_{ii}=0$. For a lottery $p$, regret is at most $\max_j\sum_i p_i U_{ij}$. We minimize this expression over the three-action simplex using exact rationals. For the lower bound, the columns of a separate game are the regret vectors of actual same-record teachers. The audited lower endpoints give a feasible adversarial prior. For two worlds with opposite best actions, gap $a$ in the authentic world and gap $b$ in the alternative, the third action is dominated in both. Assigning probability $a/(a+b)$ to the authentic winner equalizes the two losses at $ab/(a+b)$. The same value follows from the prior assigning $b/(a+b)$ to the authentic world. Taking the nearest endpoint on the correct side accounts for all loss-interval widths. [Exact game replay](frontier.py)

## Constructing the two alternative panels

The source teacher, all nine candidates, the row map and all twelve pure/mixed input files are authenticated. The actual quantizer outputs are identified by their per-tensor fingerprints and capture receipts. Teacher logits on all 14,337 paid pure-head token IDs per row remain bit-identical. Every altered omitted logit lies strictly below the minimum retained logit. For each pair, rank the omitted tokens by the runner-up's logit minus the winner's logit and then by ascending token ID. At fixed retained probabilities, omitted mass and coordinate cap, moving mass from a lower coefficient to a higher unsaturated coefficient increases that contrast. Filling in that order gives its continuous optimum. This computation supplied a target for constructing actual finite FP32 rows.

The first search changed all filled logits through one common shift. The ddd/dug alternative reversed seven menus, with a lead of 0.00044497. The ugd/udg alternative left ugd ahead by 0.00089596. Of 2,817 probes, 2,793 changed the paid peak log-probability and 24 matched the whole serialized row. The second search also allowed a prefix of ranked coordinates to use the upper of two nearby FP32 values, as registered. Of its 1,033 probes, 1,009 changed the paid peak and 24 matched. Its attained mean contrast gains were 0.00816717699 and 0.00806562943, against the continuous targets 0.00818522296 and 0.00807736714. Both final alternatives altered all twelve rows. Their six pure documents each matched every byte of the originals. Their six mixed documents each changed when re-emitted. Both full search ledgers reproduced byte-for-byte in a fresh temporary directory. [Common-shift trials](common-search.json.gz) · [Subset-shift trials](split-search.json.gz) · [Compact reconstruction recipes](recipes.json)

The alternative teachers are specified FP32 outputs on fixed positions. The candidate distributions come from the nine actual projection-quantized models. The conclusion applies to guarantees over FP32 output panels consistent with the observed bytes. Requiring the teacher itself to come from a specified model family would change that set.

## Independent numerical and physical checks

`search.py` uses the original bitmap writer, pinned qeval, one-thread Torch 2.6.0+cpu with AVX2, and a fresh compilation of the scalar b13032 Windows UCRT writer. It checks compiler, DLL and source hashes. Each of the three panels passes through both writers for all six documents. Identical record means identical headers, per-row tail fields, masks and FP32 head log-probabilities. The interval evaluation calls the pre-existing certified-softmax scorer, expressing each absolute KL as its contrast against the teacher itself.

`reconstruct.py` independently decodes the paid masks and uses standard-library sorting, exact stored FP32 bit patterns and source-array digests. It checks the SHA of each reconstructed row and the original bits of every retained coordinate. The three concatenated RFC panels are independently identified in `verified.json`. With `--physical`, `verify.py` also independently serializes qeval's results on all eighteen reconstructed pure documents and compares the complete row payloads against the original files authenticated by their full SHA.

The second loss evaluation uses a separate exponential enclosure. For exact FP32 inputs promoted to binary64, the observed shifted arguments have magnitude below 128. Write the rounded nonnegative shift as $n+r$ with integer $n$ and $0\le r<1$. Sterbenz subtraction gives the exact remainder for $n>0$. For each integer $n$, decimal exponential at 72-digit precision with adjacent decimal and binary bounds encloses $e^{-n}$. Compute the degree-24 alternating Taylor polynomial for $e^{-r}$ by Horner recursion $h\leftarrow 1-rh/k$ for $k=24,\ldots,1$. Exact intermediate values lie in [0,1]. Each step amplifies existing error by at most one and adds at most four binary64 units of roundoff. The shift-rounding error is at most $2^{-46}$, and the Taylor remainder is at most $1/25!$. The absolute buffer $2^{-40}$ covers all three sources. Bound the products, divisions, binary-tree sums, softmax normalizers, inner products and final losses outwards, taking decimal logarithms between directed endpoints. For every candidate and world these independent intervals intersect the original scorer's intervals. The two-world game is solved twice, with exact lower and upper endpoint matrices. The scripts require matching primal and dual values.

## Offline replay

Run from the repository root with the retained `../selfrun-common-input/heldout-layout/lfm350` data. The first and fourth commands use only Python's standard library. The second needs the registered Torch environment and NumPy. The third also requires the pinned writer source, Zig 0.13.0 and Windows UCRT.

~~~powershell
$dir='research/prospective-audit/selfrun-common-input/heldout-layout/real-menu-witness'
python -B "$dir/reconstruct.py" ddd-dug
& ../qeval-env/Scripts/python.exe -B "$dir/verify.py" --physical --out "$dir/verified.json"
& ../qeval-env/Scripts/python.exe -B "$dir/search.py" --out "$env:TEMP/lfm-rfc-witness-fresh.json.gz"
python -B "$dir/frontier.py" --out "$dir/frontier.json"
~~~

Use `ugd-udg` to rebuild the other alternative and `--out FRESH.f32` to write the twelve little-endian rows. Use `--common-only` on the search command for the first search ledger. The earlier coordinate-order witnesses used constructed decision menus and physically repeated files. This experiment fixes the original deployment menus and checks the third real action in each. [Earlier physical witnesses](../../census/mixed-record/record-order-witness/README.md)
