# Sparse cache packets at equal total cost

Each of the 12 files is a physical 393,216-byte evaluation panel. For each checkpoint the uniform packets spend 1,022 exceptions per row. A shared prior costs 50,257, 50,272 or 50,304 bytes, respectively, leaving 891 exceptions per row. Source data are the earlier WikiText and Federalist FP32 archives. The metric is teacher-to-decoded-cache KL in nat per row. No new network inference was required. The prior is fitted on WikiText, and all reported comparisons use 48 whole Federalist essays. Each of their two positions receives equal weight.

| Mean KL | Uniform top-k | Uniform window | Prior top-k | Prior refitted |
|---|---:|---:|---:|---:|
| DistilGPT2 | .077604 | .077604 | .108967 | .090693 |
| OPT-125m | .067234 | .067234 | .111027 | .092186 |
| Pythia-1B | .037144 | .037144 | .065959 | .055745 |

The joint prediction failed at all three checkpoints. Relative to uniform top-k, refitted-prior packets increased the mean KL by 16.87%, 37.11% and 50.08%. Within the same prior family refitting reduced KL by 16.77%, 16.97% and 15.49%. Mean paired improvements in this latter comparison and marginal 95% essay intervals were .01827 [.01304,.02447], .01884 [.01285,.02637], .01021 [.00637,.01506]. The uniform window and ordinary top-k had identical divergence in all 288 paired rows. The two corpora, finite prior estimation, quantization and the required side bytes all enter the comparison; it does not isolate a causal explanation for the loss increase.

From the repository root, run `python experiments/sparse_tail.py` to check the packet hashes and rebuild the table and intervals from the row observations. To re-encode, use `python experiments/sparse_tail.py --rescore --cache PATH_TO_STRONG_CACHE --out PATH_TO_NEW_DIRECTORY`; the six named reference archives and their checksums are included in the complete handoff. The command requires NumPy. The inference run declarations for the original inputs specify model revisions, device and raw output digests. [Forecast and stopping rule](../../docs/SPARSE_TAIL_PROTOCOL.md) · [Independent physical reconstruction](../../docs/SPARSE_TAIL_REVIEW.md) · [Theory and counterexample](../../docs/SPARSE_SUPPORT_THEORY.md)
