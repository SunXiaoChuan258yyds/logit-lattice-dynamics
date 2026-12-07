# Prospective native cache results

The three frozen packet configurations were scored against their released dense cell means. Their six cells and eleven readers yielded 330 pairwise intervals. All contain the independently averaged per-document dense differences; no certified strict sign was wrong. The preregistered storage gate passed in 4 of four primary cells, with informative primary cells in each family.

| Configuration | Corpus | Dense winner | Runner-up margin | Largest regret | First tested bits | Strict pairs at 8 | Matched 8-bit point / certified count |
|---|---|---|---:|---:|---:|---:|---|
| pythia-160m-50304 | gum-dev | mradermacher-165563a1 | 0.009589155 | 0.011622303 | 8 | 3/6 | mradermacher-165563a1 / 0 |
| pythia-160m-50304 | simplewiki | mradermacher-165563a1 | 0.021251367 | 0.038592557 | 8 | 6/6 | mradermacher-165563a1 / 0 |
| granite-4.0-350m-100352 | gum-dev | unsloth-9a5a78f4 | 0.082260903 | 0.091303596 | 6 | 3/3 | unsloth-9a5a78f4 / 0 |
| granite-4.0-350m-100352 | simplewiki | unsloth-9a5a78f4 | 0.071183867 | 0.08598839 | 6 | 3/3 | unsloth-9a5a78f4 / 0 |
| pythia-160m-50277 | gum-dev | mradermacher-165563a1 | 0.009589155 | 0.011622303 | 8 | 3/6 | mradermacher-165563a1 / 0 |
| pythia-160m-50277 | simplewiki | mradermacher-165563a1 | 0.021251367 | 0.038592557 | 8 | 6/6 | mradermacher-165563a1 / 0 |

Official-reader estimates in this table use the pinned b13032 source semantics on the nonconsecutive positions. Full native point and matched-row point scores, their signed errors, material reversals, and all lower and upper endpoints are retained in the per-configuration CSV and JSON. The equal-byte comparator reads complete articles while the progressive method reads higher bits for every article. Point winner agreement and a deterministic tolerance guarantee are separate outcomes.
