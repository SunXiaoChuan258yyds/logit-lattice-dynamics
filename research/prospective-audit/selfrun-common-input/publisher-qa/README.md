# Public publisher QA panel

The dataset comprises one question from each of the 48 SQuAD v1.1 development articles. The first gold annotation supplies a teacher-forced sequence; all gold annotations enter the official answer evaluation. The public prompts, labels, selection rule, file revisions and model hashes are in `inputs.json`. SQuAD was created by Rajpurkar et al. and is distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The prompts retain the original paragraph and question and add a fixed instruction. The 48-question panel is distinct from the official complete development and hidden test sets. [Data source](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json) · [Evaluation bundle](https://worksheets.codalab.org/rest/bundles/0xbcd57bee090b421c982906709c8c27e1/contents/blob/) · [Original paper](https://aclanthology.org/D16-1264/)

## Offline replay

From the repository root run `python research/prospective-audit/selfrun-common-input/publisher-qa/replay.py`. Python and NumPy suffice. The code reads only the adjacent committed files. It reconstructs the task metrics, all paired-title intervals, the four family-by-budget decisions and the 96 within-title comparisons. Answers and labels are stored next to the script. See [the results table](OUTCOMES.md).

## Reproduce

Run the commands from the repository root with the repository's pinned Windows x64 llama.cpp b13032 and compiler dependencies. `../publisher-qa` holds the original data, scorer, packets and arrays. Existing publisher GGUFs live in `../publisher-transfer/weights`. Obtain the two public files from the links above and retain the names `dev-v1.1.json` and `evaluate-v1.1.py`. Their SHA-256 values are checked by the extraction and evaluation programs. PyTorch 2.6.0+cpu and the AVX2 dispatch are recorded in the numerical forecast. The AVX2 certificate is conditional on its documented kernel contract. The common-offset certificate uses the ordered binary32 subtraction model. [Numerical contracts](../census/qeval-certificate/BOUNDS.md)

```powershell
$d = 'research/prospective-audit/selfrun-common-input/publisher-qa'
$q = '../qeval-env/Scripts/python.exe'
$reg = 'a83e92026e6b0edaadaffe8cc246c5deff40b168'
# Later joint forecast commit for both families and all registered methods
$lock = (Get-Content "$d/results.json" -Raw | ConvertFrom-Json).forecast_lock
python "$d/inputs.py"
foreach ($f in 'smol360','lfm350') {
  python "$d/capture_qa.py" $f first --registration $reg
  & $q "$d/forecast.py" pack $f
  & $q "$d/forecast.py" blind $f
}
& $q "$d/forecast.py" lock
foreach ($f in 'smol360','lfm350') {
  python "$d/capture_qa.py" $f task --registration $reg --lock $lock
}
python "$d/check_first.py" --lock $lock
python "$d/reveal.py" --lock $lock --output ../publisher-qa/recomputed
python "$d/replay.py"
```

The last command needs NumPy and the committed reduced observations only. It reconstructs max-over-gold EM and F1, title means, token-weighted NLL and paired bootstrap intervals. Full re-inference uses a fresh sibling work directory. Native runtime timings are machine-specific; result JSON records those receipts. `rows-results.json` contains all 384 model/question records with raw decoded answers, emitted IDs, first-gold target IDs, per-token NLL, exact match, F1, and dense KL. The original binary32 logits for every scored position are indexed in `raw-index.json` with the model and runtime digests. The retained continuation tokenization prepends one ASCII space to the first gold. The scores use no end-of-answer token.

The registration and numeric forecast are ordered local Git commitments. Information about these two publisher families was already available on unrelated text. The matched physical packets share one 44-byte header per question and a price ceiling per width. The midpoint returns cross-entropy, whose pair differences equal KL-risk differences under a common teacher. Matched qeval returns a coarsened KL point score. The certificates bound the dense pair differences. The additional mixed codec is in [the separate fixed-price experiment](../census/mixed-record/PROTOCOL.md).

## Numerical checks

The main risk uses the native logits from a prompt-only forward for every model and title. All later first-gold targets use a single causal answer-sequence forward. The CPU backend can return different numerical values when the batch length changes. In a post-reveal check on the first selected title, requesting only the truncated prefix moved the second-gold-token NLL by as much as 0.20734 nat in LFM350 and 0.06652 in Smol360. Replacing every later reference token at fixed length left the tested logits bit-identical for all eight files. This check isolates an input-length effect on these rows. Raw measurements and the four calculation settings are in the family-specific `*-causality-check.json` files.

The corresponding commands are `python check_generation.py FAMILY --lock COMMIT` and `python check_causality.py FAMILY --lock COMMIT` from this directory. The first compares incremental greedy decoding with full-prefix argmax on the first title. The second fixes input length while perturbing future tokens and separately varies the number of output positions.

## Acquisition and verification notes

Windows certificate-revocation lookup was temporarily unavailable during dataset retrieval. A repeat download with ordinary chain verification and best-effort revocation checking produced the pinned dataset. Before registration the input extractor switched to a streamed digest for the installed Python 3.10. The original v1.1 scorer was retrieved from the CodaLab bundle linked by the [authors' 2018 site revision](https://github.com/rajpurkar/SQuAD-explorer/blob/d295cef40e208b713f4003e62b41d9bfe68b0e5c/views/index.pug). Two guessed static paths returned 404. After the forecast lock, the independent first-position check used standard-library compensated sums because SciPy was unavailable. These setup retries produced no model predictions.
