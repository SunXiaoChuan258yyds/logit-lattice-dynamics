# Pythia-70m terminal BF16 over pretraining

## Question and information already seen

At which saved states in a single public pretraining run does casting the final FP32 logits to native BF16 incur more than +0.10 nat per observed target? At the final Pythia-70m state an earlier, separate EWT test-partition pilot already gave approximately +1.63 nat/target, while the 14m pilot was small. The trajectory and its endpoint were chosen with this knowledge. The new text, intermediate measurements and calibration-to-validation forecasts supply the new evidence. One public training trajectory conditions all comparisons.

## Frozen units and exposure

Use EleutherAI/pythia-70m, non-deduplicated current release, steps 0, 512, 4000, 16000, 32000, 64000, 96000 and 143000, in that order. Resolve release branches to immutable commits, verify official SHA-256 digests for weights and record the tokenizer and corpus checksums. The endpoint may use the model-card-attested identical main safetensors. For an intermediate branch with no official safetensors, document the missing format and seek an explicitly approved alternative before deserialization. Use FP32 eager CPU forwards in evaluation mode. Only the final logits are converted. Keep all states and all document-position pairs.

Use Universal Dependencies English EWT r2.15 en_ewt-ud-train.conllu (corpus split distinct from the pilot). Concatenate the sentence texts within each newdoc in their original order. Sort document IDs by SHA-256 of the UTF-8 string `pythia-bf16-trajectory-v1|` plus the ID. Tokenize without added special tokens. The first 32 with at least 65 tokens are calibration; the next 64 eligible documents form the concealed validation split. The calibration selection stops immediately upon accepting its 32nd document; no forward pass or outcome for subsequent documents precedes the numeric lock. Score targets at zero-based indices 8,16,24,32,40,48,56,64 in each 65-token prefix. The held-out documents stay paired across steps and centers; each document and each of its eight positions have equal weight. Archive hashed document identities; keep text, target identities and model weights in private cache.

## Four transforms and a deterministic certificate

From a clean row z compute p=softmax(z) in FP64. The four subtractions a are zero (raw), the softmax mean sum p_i z_i, max z_i, and the unweighted arithmetic mean. Round each FP64 difference directly to native BF16 round-to-nearest-even, then return to FP64 for evaluation. Preserve source FP32 logits. Use u=2^-8, tau=2^-134 for the absolute half-subnormal allowance. For each transform archive clean-to-cast KL, signed held-out target loss change and the bound U=(1/2) sum_i p_i (u|z_i-a|+tau)^2 exp(u|z_i-a|+tau). Record certificate violations (tolerance 1e-10 nat), the fraction of individual rows with U<=0.002 and mean U for each checkpoint/center. Compare centers on the same rows, report both KL and real-target changes. No certificate for hard-target change is inferred from a self-KL certificate.

## Lock before held-out outcomes

For raw casting, e_i=BF16(z_i)-z_i. On the 32 calibration documents freeze one scalar forecast per checkpoint from each rule below, using original calibration labels only for the specified supervised rule.

- Zero.
- Exact label-free KL(p||softmax(z+e)), averaged over calibration rows.
- Mean actual observed calibration hard-target CE change.
- Known-error quadratic Fisher approximation Var_p(e)/2, averaged over calibration rows.
- Approximate independent within-bin rounding errors with variances spacing_i^2/12: average sum_i p_i(1-p_i) spacing_i^2/24. spacing_i is the BF16 upward magnitude binade step at |z_i|, floored at the smallest BF16 subnormal.

No tuning or selection among these forecasts. Archive calibration rows and numerical predictions for all eight steps, checksums and commit; score validation only after the lock receipt. Compare absolute error per checkpoint and their unweighted mean for every predictor. Calibration supervision and self-KL answer distinct questions. Also report the predicted first grid point above +0.10 or none, resolving ties on steps by chronological order.

## Uncertainty and crossing rules

Use 4000 document bootstrap resamples of the 64 validation documents with NumPy PCG64 seed 652741. Reuse identical resampled indices for all checkpoints, centers and comparisons. Report pointwise percentile 95% intervals for signed hard-target change and self-KL. Tabulate all grid points; report the first observed point and the first point with lower endpoint above +0.10. Only if every preceding sampled point has upper endpoint below +0.10 can a first confirmed sampled crossing be identified unambiguously. Describe unresolved grid intervals and all later reversals. For nonmonotonicity, report adjacent paired differences with their pointwise intervals; also use two-sided Bonferroni percentile intervals at 1-0.05/7 across the seven adjacent contrasts when asserting directional reversals. The eight sampled steps do not identify the first crossing of the continuous training trajectory. Record model/row hashes, software, runtime, and both failed and passing thresholds.
