# Prospective replay-cost test on the archived LFM2 CPU panel

The Qwen5-file study's point-runner-up width order first certified a gamma-optimal action after eight of 21 cases. We transfer this order to the existing LFM2-350M CPU experiment. The earlier release publicly reports its dense and point-score selections. This is a prospective test of **replay cost** on known candidates and documents. The article widths, replay trace and random-order costs have not been measured when writing this protocol. Start reading the raw arrays for this study only after the protocol has been committed and pushed.

## Frozen finite panel and information

Use the released CPU teacher and the 16 individual FFN upgrades (layers 00 through 15) from the earlier transfer-research.zip. Use all 48 archived WikiText validation articles and prefix lengths 128, 256, 384 and 512. Keep the archived article IDs, prefix positions, output vocabulary and array order. Exclude the all-Q4 baseline and the teacher from the candidate library. The target is mean forward KL over all 192 rows with equal position weight. A case query reveals all four original FP32 teacher rows of one article. All candidate outputs are initially available. No inference or retraining is needed.

Two initially visible summaries play the same roles as on Qwen. The normalized uniform-tail point reader uses its registered BF16 log-probability top-512 encoding, including the existing guard on the tail mass. The certificate packet stores the top 512 IDs in stable descending logit order and probability floors on the grid with denominator 2^40. Reconstruct both summaries using precisely the Qwen implementations. Account for their different fields and report the uncompressed teacher bytes per case. This design measures teacher replay given the summaries and all candidate logits.

## Fixed order, stopping rule and predictions

1. Rank the 16 files by the mean normalized uniform-tail point score on the panel. Break ties by ascending layer number. Fix its winner and runner-up before using any dense results to choose an article.
2. Compute the certificate interval for the point winner minus the point runner-up on each unopened row. Sum outward-rounded row widths within each article. Freeze a single descending-width order for all 48 articles; break width ties by ascending article ID. The order remains fixed throughout the entire pass.
3. For the point winner against **each of the other 15 candidates**, sum upper bounds on its excess KL. Opening an article replaces unopened bounds by verified outward enclosures of its four archived dense rows, intersected with the unopened bounds. Stop the first time every competitor's mean upper bound is at most gamma = 1/10000 nat/token. Calculate all 49 budgets. The primary count concerns this one preselected action. If it remains uncertified at full replay, record a censored result.
4. Run the identical stopping rule for 1,000 random article orders using NumPy PCG64 with seed 20261208, permuting the lexicographically sorted IDs. Report the median (arithmetic mean of the two central counts), 2.5% and 97.5% quantiles, and full-replay cost. If full replay cannot certify the fixed action, this also censors every random order.

The two numerical predictions are scored separately:

- The fixed order certifies the preselected action within **24 of 48** articles.
- The fixed order certifies it in **strictly fewer articles than the median random order**.

A censored result supports neither prediction. No alternative candidate, order, tolerance, prefix or document set can replace a failed test.

## Independent counterexamples and arithmetic

For the fixed point winner–runner-up pair, preserve all teacher coordinates at or above the 512th logit and permute strictly lower FP32 logits to maximize the pair's excess. Require equality of the original and alternative physical packet bytes. On every unread article this gives an attainable lower bound; on a read article use the actual gap's lower enclosure. For each budget subtract its largest available positive article reductions to obtain a lower bound for every subset of at most that size. Report the resulting necessary read count alongside the fixed policy's sufficient count. The lower bound addresses the rank-ordered probability packet, with no additional constraint that the full FP32 teacher must arise from one neural network. For any interpretation in which both summaries constrain the hidden teacher, also check reproduction of the companion BF16 point packet (heads, tie order and stored values) before claiming its lower bound. A failure there limits that lower bound to the certificate packet. An inability to match the two counts is informative.

Use the Qwen verified softmax and interval routines and outward integer conversion on the grid with denominator 2^40 before aggregation. Compare integer sums with the exact rational tolerance. Record source archive and array hashes, article/position alignment, derived packet hashes, compact per-article bounds for all 15 rivals, the fixed order and all random counts. Rebuild the decision summary from the compact bounds. Report new costs exactly at this fixed panel's scope, including failures. Published dense and point results serve as alignment checks and are not new predictions.
