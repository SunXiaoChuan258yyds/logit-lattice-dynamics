# Independent native-score oracle

This directory specifies what a fixed teacher record can support for an arbitrary future candidate. The eaddario Qwen3.5-4B artifact is a 73,424,632,836-byte native cache. The checked range manifest identifies the Hub object by SHA-256 f5b0320cdcae0093d1c4c41f25baf8a361f3bd7c05087dcece74a34b25d1511e and the model repository revision f2fa3acba8fd6dafdf49195117753b1eb789bd29. The public table and file identify an actual evaluator use case. They do not establish its historical compiler, math library, contraction flags, or reduction order. [Public model card](https://huggingface.co/eaddario/Qwen3.5-4B-GGUF/blob/f2fa3acba8fd6dafdf49195117753b1eb789bd29/README.md), [public artifact](https://huggingface.co/eaddario/Qwen3.5-4B-GGUF/blob/f2fa3acba8fd6dafdf49195117753b1eb789bd29/logits/Qwen3.5-4B.logits), [range manifest](../cross-evaluator/ranges.json).

The [service equivalence theorem](theory.md) identifies the exact-real ranking statistic, its numerical and tolerance variants, and the separate target-PPL data. The [budget proof](budget.md) gives a constructive sparse upper bound and three dense-family lower bounds. These worst-case statements allow arbitrary teacher input rows and independently variable future candidate rows. The restricted range tests and the archive measurements have different quantifiers.

## Per-token interface

The reference evaluator in [native_oracle.py](native_oracle.py) checks the SHA of b13032 source, copies its unchanged per-token scoring function into a scalar translation unit, and exposes it alongside the separately implemented ordered sparse summation in [scalar.cpp](scalar.cpp). Both paths receive Windows UCRT expf and log. The flags, compiler and library hashes, extracted function hash, DLL SHA and platform constraints are in [oracle-check.json](oracle-check.json). The 12 output fields include per-row double KLD, its float-history cast, target negative log likelihoods, probability difference, first-top match and second/fourth moments. The peak absolute probability difference and per-row count are recoverable directly. Multithreaded panel aggregates can depend on the reduction order. [Pinned b13032 source](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/tools/perplexity/perplexity.cpp#L188-L267).

~~~python
from native_oracle import compiled_oracle, subset

with compiled_oracle() as oracle:
    record = oracle.score(candidate_f32_row, complete_native_u16_row_or_bytes, target_id)
    _, logp, ids = subset(complete_native_u16_row_or_bytes, len(candidate_f32_row))
    replay = oracle.sparse_score(candidate_f32_row, ids, logp[ids],
                                 target_id, logp[target_id], int(logp.argmax()))
~~~

Use complete finite candidate rows in the original vocabulary order. A native row includes the two binary32 header values, \(V\) little-endian uint16 words and one padding word for odd \(V\). The sparse interface receives decoded binary32 values. Caller-provided native rows must follow the pinned format. The theorem about distributions uses positive normalized probabilities; executable comparisons use the supplied raw float logits and assume defined finite outputs.

## Reproduction

The environment is Windows x64 with NumPy, the b13032 source at the parent checkout's sibling native-cache/upstream-perplexity.cpp, and the Zig 0.13 binary used by the existing writer audit. The compiled_oracle function accepts explicit source and Zig paths. Tests use small existing files, no network. Run from this directory with the same UCRT and rounding mode.

~~~powershell
python -B audit_oracle.py
python -B public_rows.py
python -B count.py
python -B bounded.py
python -B bounded_machine.py
~~~

Adding --save writes the corresponding JSON receipt. audit_oracle.py checks the strict cutoff, ties, odd padding, syntactically empty input, nonunit masses, large-offset cancellation, a finite reversal between proportional singletons, and 16 physical LFM350M candidate rows against the independent sparse reader. public_rows.py checks per-row hashes on 64 genuine public Qwen cache rows against two independent paths, using a vocabulary-shifted decoded row as a numeric probe. The parent experiment's separate [real candidate runner](../cross-evaluator/reveal.py) uses this same interface with actual forward arrays. count.py and bounded_machine.py run additional genuine teacher writer/score fixtures; the separating candidates in the information bounds are mathematical queries, not a claim of trained model reachability. [Oracle checks](oracle-check.json), [public checks](public-check.json), [large-logit bound](machine-bound.json), [bounded real packing](bounded-packing.json), [bounded scalar packing](bounded-machine.json).
