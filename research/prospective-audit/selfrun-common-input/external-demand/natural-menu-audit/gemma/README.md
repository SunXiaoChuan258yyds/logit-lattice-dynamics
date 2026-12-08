# A natural three-file obstruction on Gemma-3-270m-it

At tolerance 0.63 nat per evaluated position, all 21 binary menus of the seven original released quantizations have a common acceptable action on the 1865 Lincoln document, yet the menu IQ4_NL, Q3_K_M, Q4_K_M fails. The compatible teacher cell is IQ4_XS, Q4_1, Q4_K_S. Each offered pair may choose its own action, and a file offered as a candidate is excluded as the teacher. The full historical BF16 model is unnecessary for this example. The interval is [0.6281264307677842, 0.6328339621057719) to the printed precision. The exact endpoints and all 21 binary decisions are in [the witness](doc08-witness.json).

| Rejected file on the triple | Hidden teacher | Better offered file | Excess in nats |
|---|---|---|---:|
| IQ4_NL | Q4_1 | Q3_K_M | 0.6328339621 |
| Q3_K_M | Q4_K_S | Q4_K_M | 1.0313828531 |
| Q4_K_M | IQ4_XS | IQ4_NL | 0.6956503675 |

The source is the independently published Gemma-3-270m-it GGUF catalogue used in the earlier service trial. Both original positions of the excerpt from Lincoln’s second inaugural address enter with equal weight. They are zero-based prefix positions 68 and 70, with next-token IDs 1523 and 5420. The seven original advertised quantizations have different tensor payloads and share the audited tokenization. The native measure is the b13032 executable forward-KL statistic computed from its quantized teacher record, active-coordinate cutoff and binary64 accumulator. Every score was recomputed from logits. The self-comparison diagonal is absent. Exact rational arithmetic on the returned binary64 values gives the reported means, comparisons and threshold endpoints. [Publisher’s immutable revision](https://huggingface.co/bartowski/google_gemma-3-270m-it-GGUF/tree/d127a4e2c6ed47fdf409a956867b604c040432f9) · [Corpus source](https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/inaugural.zip)

## Coverage and null outcomes

The census covers 24 individually registered prediction positions, the 12 complete two-position document means, two original six-document panel means and the pooled 24-position mean. These 39 units share observations. The message cell is a possible grouping of teacher identities in the finite calibration game. The original publisher files identify their source models; no physical cache collision was observed or required. An interval here means the exact set [B,F) on which every unrestricted pair passes but a larger menu fails, with B the binary maximum and F the all-menu maximum for the same cell. Each interval counted below has positive width. Both the whole-catalogue and the restricted subcatalogue counts have zero cases crossing either 0.0001 or 0.0002 nat in every role assignment and unit.

| Teacher and candidate pool | Unit | Positive whole-catalogue cells | Cells tested | Largest width (nat) | Positive disjoint 3-teacher, 3-file assignments |
|---|---|---:|---:|---:|---:|
| 7 quantizations / same 7 | doc08 | 2 | 127 | 0.0047075313 | 1 / 140 |
| 8 incl. BF16 / 7 quantizations | doc08 | 6 | 255 | 0.0047075313 | 2 / 350 |
| 8 incl. BF16 / 7 quantizations | row09 | 8 | 255 | 0.0148238432 | 1 / 350 |
| 8 incl. BF16 / same 8 | doc08 | 6 | 255 | 0.0047075313 | 2 / 560 |
| 8 incl. BF16 / same 8 | row09 | 8 | 255 | 0.0000596977 | 1 / 560 |
| 8 incl. BF16 / same 8 | row01 | 0 | 255 | 0 | 1 / 560 |

Every unit and assignment omitted from the table has zero positive whole-catalogue cells and zero positive disjoint 3-by-3 assignments at **any** tolerance. In particular all three pooled analyses and both original panel means give zero. For the eight-teacher, seven-candidate service, the row09 exception uses the second registered position of the 1805 Jefferson document. The seven-only roles remove that position’s effect. For eight symmetric roles, the row01 signal occurs only after restricting the available candidate pool. In the eight-teacher, seven-candidate role, the 3-by-3 count with BF16 as a possible teacher is 1 / 210 both on doc08 and on row09. Widths of at least 0.0002 nat and crossings of the low target tolerances are separate statistics. Thresholds far above the original tolerance cannot establish a changed customer decision at that tolerance or an external frequency of use.

Pythia and Smol each have five distinct compatible released GGUF model tensors in the assigned publisher-forecast archive. A higher-order non-self cycle needs three candidate names and three further, distinct teacher names. Thus neither catalogue admits such a cycle. The [ledger](native-ledger.json) includes source identities and the five independently bound full-file digests for each family.

## Reproduction

From the repository root, enter `research/prospective-audit/selfrun-common-input/external-demand/natural-menu-audit/gemma` before running these commands. CHECKOUT, RAW, ZIG_EXE and OUT denote the source checkout, raw-data directory, Zig executable and output directory. Use absolute paths and direct regenerated files to a separate output directory.

The standard-library portion runs on an extracted copy of this directory with Python 3.10 or later. The original replay target is Windows x64 with UCRT. 

~~~sh
python -I -S -B verify_results.py
python -I -S -B make_witness.py
~~~

To regenerate the ledger, use the original checkout at c9333c17839f61690004985972fb17619f7cd497 and its adjacent historical raw-data directories. The native script checks every consumed source subtree against that commit if the current branch has advanced. Provide a path to the original upstream b13032 source at RAW/native-cache/upstream-perplexity.cpp, the pinned DLLs at RAW/native-cache/bin, the Gemma weights, captures and corpus at RAW/selfrun-service-trial, and the two historical model catalogues at RAW/publisher-forecast-raw. Source identities and expected file hashes are retained in the ledger, and the historical acquisition scripts under the checkout’s selfrun-common-input/service-trial/acquisition and publisher-forecast directories specify the original rows and how to obtain those inputs. The writer is compiled from the unchanged upstream function, and the scorer’s reference inner loop is compiled from the exact source used in the paper. The executable CPU forward compares all freshly generated logits to the stored array by binary32 bit pattern.

~~~sh
python -B native_scores.py --repo CHECKOUT --raw-base RAW --stage score --zig ZIG_EXE --output OUT
python -B native_scores.py --repo CHECKOUT --raw-base RAW --stage forward --output OUT
python -I -S -B enumerate_menus.py --source OUT/native-ledger.json --output OUT
python -I -S -B verify_results.py OUT
python -I -S -B make_witness.py OUT
~~~

[The full enumeration](menu-results.json) supplies signed comparison counts, exact denominators, 3-by-3 and unrestricted disjoint subcatalogues and the diagnostic allowing the cell to overlap a catalogue. [The full cell list](all-cells.jsonl.gz) has each maximum’s attaining menu and numerator. [Positive restricted catalogues](local-positive.jsonl.gz) carry both endpoints for every strict difference. [The material certificates](material-certificates.jsonl.gz) give a best decision on every pair and a witness against every file in the larger menu for each local interval of width at least 0.0002. Mask bit i refers to names[i] in the ledger. Integer numerators share the unit denominator in menu-results.json. The [independent verifier](verify_results.py) builds teacher-wise pairwise contrasts and checks all cells and restricted catalogues, including all negatives and exact zeroes. The [fresh forward receipt](fresh-forwards.json) reports the bitwise equality checks for the individual GGUF files. The protocol and its amendment were sealed before cross-teacher scores were calculated. There was no selection of text positions or weighting after the reveal. [Protocol](PROTOCOL.md) · [Amendment](PROTOCOL-ADDENDUM.md)

