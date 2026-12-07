# External article validation

[The design](PROTOCOL.md) locks two actions, five comparisons and a shared 128-article sample. The public manifest contains only IDs, attribution links and digests. The selected text is retrievable from the pinned [Wikimedia Wikipedia snapshot](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.simple). Do not publish the private token file with the manifest.

Run from the repository root. The locations below are placeholders for the previously verified corpus cache, GGUF library and captures.

~~~text
python -B research/prospective-audit/transfer/selection.py --sources <simple-parquet-and-GUM-directory> --old-gum-panel <previous-GUM-panel.json> --old-sources <prospective-corpus/candidates.json> --captures <original-captures> --library <audited-GGUF-library> --dll <llama-cpu-bin> --manifest research/prospective-audit/transfer/articles.json --private-tokens <local-work/tokens.npz>
~~~

Selection opens the original models with the native vocabulary-only setting. It creates no inference contexts. The full original eligibility frame and all exclusion counts are checked before the selection manifest is written.

Once the protocol, code and the manifest have been committed and published, use their exact Git commit and the SHA-256 of the manifest file. Scoring verifies the sealed files, all private token-prefix hashes, the runtime and the complete model file digests before computing the external measurements.

~~~text
python -B research/prospective-audit/transfer/score.py --seal <Git-commit> --manifest research/prospective-audit/transfer/articles.json --manifest-sha256 <SHA-256> --private-tokens <local-work/tokens.npz> --library <audited-GGUF-library> --dll <llama-cpu-bin> --captures <original-captures> --work <local-temporary-directory> --output <result-directory>
python -B research/prospective-audit/transfer/evaluate.py --manifest research/prospective-audit/transfer/articles.json --scores <result-directory>/article-scores.csv --output <result-directory>
~~~

The score table contains four teacher-KL positions and the average of 127 observed-token NLL terms per file and article. The paired table contains all five contrasts per article. The bootstrap resamples one article index array for both tokenizers and all files. Its one-sided confidence limits assess differences on this specified article source.
