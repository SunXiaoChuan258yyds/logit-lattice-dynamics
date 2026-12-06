# Partial readback of a four-bit teacher cache

Reading 5.74–7.60% of the packed code blocks allowed the auditor to use four-bit storage on 822 of 2,304 rows at a forward-KL budget of 0.01 nat. The cost prediction failed. We had predicted an average gap of at most 0.25 bit per logit to a fully observed five-format writer on at least two checkpoints. Only DistilGPT2 met that target. All three used less than 10% of the code blocks on average. The two registered predictions each required both cost and reads to meet their thresholds. [Locked protocol](../../docs/PARTIAL_PROTOCOL.md) · [Public commit before inference](https://github.com/SunXiaoChuan258yyds/logit-lattice-dynamics/commit/9089c431d5603a3ed9df8a11c50c768174438272) · [Complete results](summary.json)

## Which formats can the readback certify?

Each checkpoint produced 768 FP32 rows from the same 48 essays in *The Federalist Papers*. Each essay contributed 16 next-token positions. The auditor knows the clean teacher row and the per-coordinate error limits of a blockwise UINT4 cache. It reads complete code blocks at selected indices, accepts UINT4 if the resulting upper endpoint clears budget, and rejects it if a lower endpoint exceeds budget. At the read cap, an unresolved row uses the cheapest non-UINT4 format certified by its zero tangent. The menu also includes scaled E4M3FN, symmetric INT8, BF16 and FP32. All bit counts include code, tag, padding and format metadata. [Physical encoding definitions](../storage/README.md)

| Checkpoint | Cost without reads | Partial-read cost | Full-menu realized-KL oracle | Partial minus oracle, paired 95% interval | Blocks read [95%] | Accept / reject / unresolved |
|---|---:|---:|---:|---:|---:|---:|
| DistilGPT2 | 8.0213 | 7.1791 | 6.9890 | 0.1901 [0.1367, 0.2487] | 5.74% [5.16%, 6.31%] | 213 / 488 / 67 |
| OPT-125m | 8.0005 | 7.0904 | 6.6803 | 0.4101 [0.3437, 0.4805] | 6.82% [6.17%, 7.49%] | 233 / 407 / 128 |
| Pythia-1B | 8.0005 | 6.5316 | 6.1643 | 0.3672 [0.3047, 0.4297] | 7.60% [6.92%, 8.26%] | 376 / 283 / 109 |

Costs are bits per logit. The zero-read UINT4 upper endpoint exceeded the primary budget on every row. The full-menu oracle may trial-encode all five actual formats. A full read of UINT4 with the same certified fallback achieved 6.9994, 6.6803 and 6.1643 bits, respectively. At this budget almost all of the gap therefore came from uncertainty about UINT4. Across all five orders and all three budgets every chosen format met its measured forward-KL limit. Signed mean next-token excess for the primary rule was +0.00127 [−0.00509, +0.00754], +0.00350 [−0.00075, +0.00819] and +0.00007 [−0.00446, +0.00430] nat/target, in the table's order. All intervals resample essays. These essays have three authors and a common historical setting.

## What does the block order change?

Entries below give bit cost followed by the percentage of code blocks read at 0.01 nat. The primary order ranks a block by the sum of `p_i*(1-p_i)*t_i^2`. All methods see the same public input and the same maximum of 196 of 786 blocks.

| Order | DistilGPT2 | OPT-125m | Pythia-1B |
|---|---:|---:|---:|
| Primary | 7.1791 / 5.74% | 7.0904 / 6.82% | 6.5316 / 7.60% |
| Probability mass | 7.1791 / 5.72% | 7.1100 / 6.83% | 6.5316 / 7.61% |
| Expected tangent decrease | 7.1752 / 5.75% | 7.0904 / 6.82% | 6.5316 / 7.60% |
| Vocabulary order | 7.4668 / 8.83% | 7.5435 / 9.78% | 7.2582 / 12.76% |
| Fixed random order | 7.9550 / 23.60% | 7.9849 / 24.89% | 7.9263 / 24.21% |

Mass ordering cost the same average number of bits on DistilGPT2 and Pythia-1B. On OPT the primary order saved 0.01953 bit/logit [0.00391, 0.04296] relative to mass ordering. Vocabulary order and random order required more reads and more storage at every checkpoint. At the matched depth of 49 blocks the primary order left 233, 245 and 300 rows unresolved out of 768. At 196 blocks these counts fell to 67, 128 and 109.

The primary restricted observer made 45.14, 53.61 and 59.74 block calls per row on average. The packed code payload it requested averaged 1,444, 1,716 and 1,912 bytes. All 786 groups have eight metadata bytes apiece. Reading those 6,288 bytes as well gives 24.61%, 25.47% and 26.08% of the complete UINT4 code-plus-metadata stream. The clean teacher row, per-format byte tag and computation are outside these traffic fractions. A trusted deterministic encoder can reproduce the nominal codes directly. The selective-read guarantee concerns a producer whose unseen coordinate errors satisfy the declared envelope.

## Budget sensitivity

| Budget | Checkpoint | Partial bits | Full-menu oracle bits | Full UINT4 read with certified fallback | Mean blocks read | Unresolved / 768 |
|---|---|---:|---:|---:|---:|---:|
| 0.002 | DistilGPT2 | 15.1448 | 9.0006 | 15.0732 | 1.11% | 6 |
| 0.002 | OPT-125m | 15.1851 | 7.9408 | 15.0132 | 1.17% | 12 |
| 0.002 | Pythia-1B | 14.2476 | 7.7752 | 14.0041 | 2.27% | 19 |
| 0.03 | DistilGPT2 | 5.5440 | 5.1105 | 5.1105 | 8.66% | 115 |
| 0.03 | OPT-125m | 5.3640 | 5.3328 | 5.3328 | 3.07% | 9 |
| 0.03 | Pythia-1B | 5.2307 | 5.1799 | 5.1799 | 4.45% | 15 |

At the tightest budget even reading every UINT4 block left a large difference from full-menu trial encoding. The certified fallback often declined cheaper eight-bit formats whose realized errors fell within budget. Additional UINT4 observations cannot recover that difference.

## Evidence and reproduction

All 85 essays in Project Gutenberg ebook 1404 met the length threshold in all tokenizers. The locked hash rule selected 48. Essay 15 has no salutation matching the specified expression and used the preregistered fallback. The original byte digest and checkpoint file digests are recorded per model. No essay text or full clean logit matrix is included. [Publisher and copyright](https://www.gutenberg.org/ebooks/1404) · [Original UTF-8 text](https://www.gutenberg.org/cache/epub/1404/pg1404.txt)

The primary observer executed sequentially, with its sole code accessor returning one requested block. A separate full-information scoring pass generated exact KL and actual target loss; five capped replays wrote every queried index and every successive lower and upper endpoint into the archives. This experiment measured the code-access requirement in memory. It did not measure a network or disk throughput gain. Across 2,269,440 archived bounds, the largest observed violation was zero. Independent input-to-output arithmetic for the full-read endpoint differed from exact-codec KL by at most `2.02e-16` nat. The direct sequential observer and the batched prefix evaluation gave the same primary stop and classification on every row. A separate scalar replay checked storage, code bytes, all archived enclosures and all 2,304 primary stops. [Independent replay](verification.json)

| Model | Candidate measurements and observed stops | Prefix indices and endpoints | Provenance |
|---|---|---|---|
| DistilGPT2 | [CSV](distilgpt2-rows.csv.gz) | [NPZ](distilgpt2-paths.npz) | [Run](distilgpt2-run.json) |
| OPT-125m | [CSV](opt-125m-rows.csv.gz) | [NPZ](opt-125m-paths.npz) | [Run](opt-125m-run.json) |
| Pythia-1B | [CSV](pythia-1b-rows.csv.gz) | [NPZ](pythia-1b-paths.npz) | [Run](pythia-1b-run.json) |

From the repository root, Python and NumPy suffice for offline replay.

```sh
python experiments/partial_score.py --out reproduced/partial/summary.json
python experiments/partial_verify.py --summary reproduced/partial/summary.json
```

For a physical rerun, use the dependencies and local checkpoints documented in the [storage audit](../storage/README.md). The script processes one essay at a time. Run the offline steps again after generating the records.

```sh
python experiments/partial_experiment.py --lock 9089c431d5603a3ed9df8a11c50c768174438272 --text GUTENBERG_1404_TXT --distilgpt2 DISTIL_DIR --opt-125m OPT_DIR --pythia-1b PYTHIA_DIR
```
