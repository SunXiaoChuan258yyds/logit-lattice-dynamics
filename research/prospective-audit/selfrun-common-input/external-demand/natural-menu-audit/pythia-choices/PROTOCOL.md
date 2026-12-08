# Pythia on MMLU, protocol locked before reading score records

The question is whether choosing one fixed file after seeing a menu can fail when each of its pairs succeeds, at the same tolerance. The historical model identities are the eight deduplicated-Pile Pythia models in the original suite, in ascending size, as evaluated by the first Open LLM Leaderboard on 19 July 2023. Their full released distributions on the recorded answer choices, when identifiable, are the observations. We have read directory metadata, file names and sizes, the Pythia model and leaderboard descriptions, and documentation on how MMLU likelihoods are scored. We have not examined the per-model score records or computed any contrast. This is a local order-of-operations record for an analysis of already-public records.

## Locked inputs

Use every available 5-shot hendrycksTest subject from that day for each of the eight models (the 57 subject names in all eight file inventories). Include every matching test question, without looking at the answer key or any model's correctness. Require exact identity of the displayed question, alternatives and shared model input across the eight records, in the same option order. Verify the identity and meaning of each choice likelihood from the stored prompt and evaluated continuations or the historical evaluator. If the archive contains separate text-continuation likelihoods instead of next-letter likelihoods, label the normalized choice score accordingly. If archived values cannot yield relative likelihoods, stop and report the missing field without proposing pseudoprobabilities. If exact common input cannot be established for some rows, document failures, omit those rows throughout all eight models, separately give the denominator and qualify the conditional estimand.

The eight archived dataset repositories are under open-llm-leaderboard-old/details_EleutherAI__pythia-{size}-deduped. Repository revisions in ascending size order:

| Size | Dataset revision |
|---|---|
|70m|74db4fc37ffb3147ff91faddcedc9bc65b5322b1|
|160m|401223c80b49c2c0fc6e2c286d852db95b25ef09|
|410m|f7c7b91f1e8d03427a5f6f730811e8295ea3aba3|
|1b|41c9f908b8232edd6062843b11586296206ca15c|
|1.4b|18512209ae9e70d27e0fc87c136273ef078e87fb|
|2.8b|da3a2ffe5a763a95c286f24ea11850ce77a8e0fb|
|6.9b|5c0474146c8f21c90d56f10e8bd45acda803611a|
|12b|59be791c9d6a7d48ae862f20a057fee31990dbb3|

## Prespecified comparison

Let U be this complete size roster. In the primary analysis the message does not identify the teacher, so its cell is C=U. For every offered subset M of sizes 2 through 7, teachers are all models in U outside M, both for that menu and afresh for every pair. Thus pair checks in a three-model menu include the third candidate as an additional eligible teacher. For a fixed evaluation unit B define L(t,a) as mean forward KL from t to a on the four-answer distributions, in natural logarithms, with equal weight to each question. The reader must choose a single action in M for the whole unit. Compute r(M) = min over a in M, max over eligible t of [L(t,a) minus min over b in M of L(t,b)]. Put p(M) equal to the largest r(P) for its own two-model subsets P. The primary tolerance, gamma = 0.0001 nats per question, is copied from the pre-existing catalogue study.

The primary unit is the entire 57-subject test, microaveraged across all common questions. Predict that there exists an M of size at least three with p(M) <= gamma < r(M). Report all tested counts and both endpoints, including failure. Separately compare max over all pairs to max over all menus; a local failure can coexist with equality of these two global maxima. Also give the result on the fixed sub-billion-parameter pool {70m,160m,410m}, a naturally named three-file offering, using the same teacher rule. The eight-model offering has zero eligible non-self teachers and is outside the game.

Prespecified secondary units are every complete subject separately and every individual common test question. On each unit run the identical enumerations, report the denominator by unit and menu size, the number of units with a witness, the count specifically for the sub-billion pool, and distinguish a strict ternary witness from one of other sizes. For continuous sensitivity report all intervals [p(M),r(M)) of positive width by counts and the clearest example ordered by greatest width, breaking ties by alphabetical subject, within-subject archive order and ascending menu bitmask. Compare the global maximum over pairs versus all menus for the same units. Secondary fixed tolerance results and threshold sensitivity are separate from the primary prediction. A question-level result is evidence for a one-prompt choice only and does not establish a failure for selecting one file over many prompts.

As an additional teacher-disclosure diagnostic, use the two threshold cells fixed by file size before reading any scores, C_small = {70m,160m,410m} and C_large = {1b,1.4b,2.8b,6.9b,12b}. For each, enumerate the same menu family on U, excluding menus and pairs with no eligible teachers; if a menu has any eligible teacher, each of its own pairs does too. Distinguish these diagnostics from the primary unknown-teacher outcome.

Record all attained positive and negative counts even if no fixed-tolerance instances are found. Use a conservative numerical margin of 1e-12 nats on either side for counts called strict; report any ambiguous threshold comparison. Recompute disclosed witnesses and all primary endpoints independently using higher precision and the full formula including the teacher entropy. Test against a direct enumeration on aggregate and sampled single-question units. Share the comparison outputs, reproducible script, archived schema, URLs and hashes. With many dependent submenus/positions the counts describe this catalogue only and give no population prevalence or demand measurement.
