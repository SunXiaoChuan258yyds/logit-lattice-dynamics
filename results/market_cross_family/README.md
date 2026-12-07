# Reproducing the LFM2 cross-family replay test

The preregistered decision is in `docs/MARKET_CROSS_FAMILY_PROTOCOL.md` at commit `e8e9eb760e6f8c32e3e501bcfd9a2efa78dea316`. The archive contains one CPU teacher and 16 candidate files for 48 articles with four prefixes each. A read reveals the four teacher rows for one article. Each raw read costs 1,048,576 bytes. Before any read, each article supplies 8,192 bytes of BF16 point packets and 24,576 bytes of certificate packets. Candidate logits are supplied in full.

The point reader selected layer 01 and placed layer 00 second. Its two historical packet-field hashes matched. After 34 fixed-order reads the largest certified upper bound on layer 01's excess over another file was 0.000544432 nats/token. After 35 reads it was −0.000602697. Consequently the fixed order first certified both $10^{-4}$-optimality and strict optimality at **35/48**. This used 35 MiB of raw teacher rows, versus 48 MiB at full replay. The 1,000 random costs ranged from 38 to 46, with median **43** and central 95% interval **[40, 45]**. The prediction of certification within 24 articles failed. The prediction of a lower cost than the random median passed.

The preregistered FP32 permutation witness proves that every certificate must open at least **33 articles** with the probability packet. At budget 32 its lower bound on worst-case excess was 0.000489363. All 192 alternative rows reproduced that packet. Requiring equality of the companion point packet retained 183 alternatives. Using the original values on the other nine rows gave a **32-article** lower bound, with excess at least 0.000565711 after any 31 reads. The signed dense gap for layer 01 minus layer 00 was about −0.00963208 on the archived teacher and +0.05599602 on the strict-packet alternative. Every other candidate exceeded layer 01 by more than the tolerance on the archived teacher. A subsequent construction concentrated the tail mass on tokens favoring layer 00 and proved that **35 articles are necessary and sufficient under either packet contract**. The registered permutation results are retained here. [Post hoc FP32 construction and integer proof](../../research/verification-cost/lfm-exact/README.md)

From the repository root, regenerate the decision from compact records with

```sh
python experiments/market_cross_family.py --out results/market_cross_family
```

To regenerate the records too, use a separate output directory. The original run used Python 3.10.10 and NumPy 2.2.6 on Windows. The program checks the full source ZIP SHA-256, streams its 17 registered arrays into a temporary directory and verifies their NPY and FP32 payload digests. The temporary files require 856 MB and are removed after scoring.

```sh
python experiments/market_cross_family.py --archive "/path/to/transfer-research.zip" --out build/market_cross_family
```

`order.json` identifies every archive member and gives the point scores, article order and packet hashes. Each row of `article-bounds.csv` gives the sum over an article's four prefixes for the chosen candidate minus one rival. The columns enclose this excess before and after a read. Integers in the tables use the grid with denominator $2^{40}$. For any selection of opened articles, sum the corresponding four-row article bounds and divide by $192\cdot2^{40}$ to obtain mean nats/token.

`permutation.csv` gives the actual gap and the attained alternative gap for the chosen pair at each prefix. Reconstruct the alternative by fixing every teacher logit at or above rank 512, sorting the remaining FP32 values, and assigning them in ascending order of the exact rival-minus-choice logit difference, with stable token-ID ties. The row includes the alternative FP32 digest, the digest of the identical strict packet, and equality of the companion point-packet fields. `summary.json` contains the full fixed trace, all 1,000 random first-passage counts, and the necessary-read curves for each information set. Divide the recorded numerators by $192\cdot2^{40}$.
