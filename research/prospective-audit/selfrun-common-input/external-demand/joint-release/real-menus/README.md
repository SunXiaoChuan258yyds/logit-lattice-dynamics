# What the second metric costs on released weights

On all 383 positions of WikiText block 147, four teacher messages suffice to answer every exact KL-threshold query, but the joint KL and agreement gate requires all seven. Even a named Unsloth comparator increases from two to four messages. These are optima over all deterministic zero-error encoders on the measured, calibrated table. The inputs are released, unmodified GGUF weights. A named and fully calibrated teacher costs zero to identify. [Analysis design](DESIGN.md) · [All witnesses and optimal colorings](results.json)

| Teacher identity hidden from reader | Exact KL gate | Exact top-1 gate | Both gates |
|---|---:|---:|---:|
| Block 147, any ordered comparison | 4 messages | 7 | 7 |
| Block 147, comparator fixed to Unsloth | 2 | 4 | 4 |
| One encoder for all 17 passages, any ordered comparison | 7 | 7 | 7 |
| One encoder for all 17 passages, comparator fixed to Unsloth | 6 | 6 | 6 |

For an offered candidate and comparator, a hidden teacher may be either of the other files. Two teacher identities must send distinct messages whenever one query legal for both gives different binary answers. Conversely, coloring that incompatibility graph gives a valid code. This is the classical characteristic-graph method for zero-error function computation with decoder side information. Each recorded edge has a specific passage, pair and two opposing decisions. An independent verifier can exhaust at most 877 partitions for seven possible inputs. The color index is transmitted once. The read side knows the passage, calibrated table and identities of the queried files. [Witsenhausen, 1976](https://doi.org/10.1109/TIT.1976.1055607) · [Modern computing-function formulation, §3](https://pmc.ncbi.nlm.nih.gov/articles/PMC11049120/)

Among the 16 other 32-position passages the joint gate requires more messages than the KL gate on 11 of 16, and the same on five. With only the Unsloth comparator these counts are six and ten. Over all passages, 614 of 2,401 KL passes fail agreement, including 116 of 348 against Unsloth. The 3,570 ordered non-self cases share seven files and 17 texts. No frequency estimate for independent users follows. Once one common encoder is required across all passages, KL alone already separates every eligible identity. [Native teacher and candidate top streams](tops.json) · [Earlier full KL ledgers](../../finite-menu-game/cross.json)

From this directory run `python -I -S -B verify.py` with only the Python standard library. To regenerate the top IDs using the pinned native writer, original logits and NumPy, run `python -B capture.py`. It verifies all 119 source array and native word stream hashes and compares 1,666 same-top flags directly with the native scorer on the two endpoint positions of each passage. Each query uses the teacher's decoded first maximum and the candidate's own first maximum. The two quantities are extracted separately.
