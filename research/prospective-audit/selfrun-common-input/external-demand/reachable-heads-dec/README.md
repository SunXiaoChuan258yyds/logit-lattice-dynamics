# How many messages do seven reachable Qwen teachers require?

On a single, fixed 383-position block, **four messages are necessary and sufficient** to choose a candidate within 0.0001 nat per position of the best file in every offered menu, when the teacher is hidden and excluded from that menu. Four messages achieve zero excess. Three messages still fail if the encoder and decoder share random coins and only the expected excess on each instance is constrained. If the decoder receives the teacher's full tied output matrix and final normalization weights, **one additional bit is necessary and sufficient**. These are one-shot communication costs for this finite, publicly calibrated family. [Exact code and witnesses](code.json) · [All finite optima](finite.json)

## Inputs, model access and cost

The seven possible teachers are six April Qwen3.5-4B GGUFs and the October Bartowski release. Each world uses one complete model throughout the same 768-token native context. Every candidate is one of the same seven physical files, evaluated in the same order of token IDs and positions, and the same candidate outputs are available to the decoder in every world consistent with its menu. The menu arrives after the writer emits its message. The experiment specifies a family of possible numerical teachers. The actual model name is hidden from the decoder. The already published reference archive used in the earlier single-teacher experiments is a different service.

We authenticated the seven complete GGUFs and original b13032 CPU forward arrays. We passed positions 384–766 through the pinned native source writer, then scored all seven real candidate rows with the original scalar b13032 source on Windows UCRT, with floating-point contraction disabled. Each entry of the 7 by 7 loss matrix is the exact rational average of 383 returned binary64 per-token KLD values. The full 18,767-field ledger fits in a 143 kB gzip file. A second calculation traversed the active IDs independently and agreed bit for bit on every entry. This statistic specifies its corpus aggregation and backend. [Source, revisions and file fingerprints](weights.json) · [Forward provenance and native stream hashes](measurement.json) · [Per-position scores](native-kld.npy.gz) · [Full sparse replay](native-check.json) · [Upstream scorer](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/tools/perplexity/perplexity.cpp#L188-L247)

All seven files have ordered vocabulary size 248,320 and hidden width 2,560. They use the embedding tensor for the ordinary next-token output, and all seven final norm tensors have identical bytes. Of 426 common tensor names, 155 have identical shape, type and payload across all seven. The April files contain 426 tensors and store 32 blocks. October has 441 tensors and declares one additional next-token-prediction block. The three distinct ordinary output matrices are as follows. [All 21 pairwise tensor comparisons](weights.json)

| Output matrix | Bytes | Files with identical output and input embedding |
|---|---:|---|
| Q6_K, SHA-256 prefix 9bb406bff3 | 521,472,000 | April Bartowski, October Bartowski, Unsloth |
| Q6_K, 592a6b53fb | 521,472,000 | naive |
| Q5_K, 719025a607 | 437,043,200 | target, target-B, target-U |

The family and all 49 loss means may be calibrated offline. The comparison grants this table and the catalogue as common information. Calibrating it used the seven dense forwards, 2,681 native teacher rows and 18,767 score calls. One future menu remains unknown to the writer. Under that convention a two-bit label is a fixed-width mathematical message. A standalone byte-aligned record costs at least one byte. [Local design](PROTOCOL.md) · [Classical zero-error coding with decoder side information](https://scl.ece.ucsb.edu/sites/default/files/publications/d03_3_0.pdf)

## Disjoint teachers and candidates

The following four teachers face a fixed pool of three different candidate files. For each pair of teachers the table gives one binary menu on which the two correct actions differ. Values are the native mean loss of the first named candidate minus that of the second, in nat per position. All twelve absolute gaps exceed the required tolerance.

| Possible teachers | Menu | First teacher | Second teacher |
|---|---|---:|---:|
| April Bartowski, target | October Bartowski, target-U | −0.02838431626 | +0.02751044670 |
| April Bartowski, target-B | naive, target-U | −0.02092254478 | +0.01165594701 |
| April Bartowski, Unsloth | naive, October Bartowski | +0.00746177148 | −0.00022646184 |
| target, target-B | naive, October Bartowski | −0.00082997858 | +0.00254940739 |
| target, Unsloth | October Bartowski, target-U | +0.02751044670 | −0.01730365303 |
| target-B, Unsloth | naive, target-U | +0.01165594701 | −0.01753011487 |

For a deterministic protocol with three possible messages, at least two of the four teachers have the same message. On the displayed menu for that pair the decoder receives the same observations, hence incurs the losing action's full gap in one world. This requires no intervention in a head, hidden state, token input or candidate logit. Each model is used as released. [Exact rational signed gaps](code.json)

For a randomized protocol, write the two absolute gaps for edge e as g(e,1) and g(e,2). Give each listed teacher–menu endpoint weight 1/g(e,i), and normalize by Z, the sum of the twelve weights. Contributions to identical inputs are added. Conditional on all random coins the protocol is deterministic, hence a colliding pair incurs at least 1/Z expected loss under this fixed input distribution. Averaging the coins and taking the largest input risk gives a worst-input lower bound of **0.00015176769005 nat**. Giving each listed endpoint equal probability yields a worst-input probability of exceeding the tolerance of at least 1/12. Both proofs allow shared and private coins independent of the input. [Prior weights and normalization](code.json)

If the decoder receives the complete teacher output matrix and final norm for free, the third row still supplies two indistinguishable possible teachers on its displayed menu. Its optimal randomized two-world loss with no additional information is the product of the two gap magnitudes divided by their sum, **0.00021979126104 nat** for that pair. Conversely, in each of the three true-head classes only one or two of the four successful message labels occur. One extra bit therefore suffices on all admissible inputs. The head fixes how a given hidden state is projected. The realized hidden states can still change with the trunk weights. [Head identities and one-bit code](code.json) · [Physical tensor identities](weights.json)

## A code for every non-self submenu

The four labels group (April Bartowski, naive, October Bartowski), (target-B), (target, target-U) and (Unsloth). One byte at native row offset four of position 384 takes seven distinct values on this roster. The encoder can read this byte from an existing native row and emit its class, without receiving the teacher name. For each label the decoder has one fixed ordering of the seven models and chooses the first offered file in that ordering. Direct comparison with the exact losses verifies zero excess on 399 admissible teacher–menu inputs across 119 distinct nontrivial menus. The seven forward evaluations and the public decoding table account for offline work. An available native header itself distinguishes all seven teachers in this experiment. [Encoder byte values and decoding orders](code.json)

| Available messages | Best deterministic worst excess over non-self menus, nat/position |
|---:|---:|
| 1 | 0.0275104467011 |
| 2 | 0.0008299785752 |
| 3 | 0.0002264618397 |
| 4 | 0 |

A public teacher identity and replay access, or a public table of its exact actions, yield zero incremental message bits. A private catalogue index gives a three-bit upper bound even without the grouping. When the writer sees the binary menu in advance, it can instead return the winning bit after scoring that menu. When the catalogue is unknown to the writer at code design, the four-label code has no established guarantee for new weights. An offline table of one teacher's ranking suffices when that teacher is identified and the whole candidate roster is fixed. These distinctions determine what the measured two bits buy.

We separately enumerated all 877 partitions of the seven possible teacher identities and every permissible submenu. Among 112 allocations of the whole roster into disjoint pools with at least two teachers and two candidates, 11 need one message, 83 need two, 16 need three, and two need four. On all binary menus omitting both possible teachers, 15 of 21 teacher pairs have a strict opposition exceeding tolerance in both worlds. Allowing the teacher itself in offered menus increases the deterministic message count to seven. There are seven reachable worlds on this block, and its 383 positions share one teacher identity. The result gives no lower bound growing with position count or vocabulary width, no prevalence estimate, and no benchmark of the original archive owner's unknown demand. [Exact minimax computation](finite.json)

The earlier public-head experiments fit and certify a known teacher output matrix. The earlier reachability controls use soft inputs or a fitted output head, and the original native storage lower bounds use many unrestricted future numerical queries. Here a fixed small roster permits an exact communication calculation on released teachers and candidates. The original logarithmic scoring rule, zero-error partition argument and the idea of caching logits for quantization evaluation are prior art. [Public teacher-head fit](../../../public-head/README.md) · [Head-conditioned bounds](../../../head-conditioned/README.md) · [Prior reachability controls](../../shared-stability/README.md) · [Unrestricted native bounds](../native-sufficiency/README.md) · [Upstream evaluation interface](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/tools/perplexity/README.md)

## Reproduction

The executable encoder reads the single octet at offset four of the first native row. The decoder takes a label and a menu of candidate IDs. For instance, `python service.py choose 0 naive october-bartowski` returns October Bartowski. A row from a different block or file can share this octet. The caller supplies the fixed seven-file and token-block contract. [Encoder and decoder](service.py)

Run `python -I -S -B -X utf8 verify.py` here for a standard-library-only check of the small ledger, all exact loss means, all 399 zero-excess actions, all 112 split optima and the two randomized lower bounds. The verifier solves the minimax problem by subset dynamic programming independently of the partition enumeration. On the original Windows weight and runtime layout, run `weights.py`, `measure.py`, `finite.py`, `codebook.py` and `check_native.py` with the existing NumPy environment to rebuild the evidence. None of these scripts requires new weight acquisition or model forwards. Institutional use of the two-bit code on new blocks would require evidence that its lookup table and input identification rule remain valid.
