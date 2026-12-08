# Rebuilding the reviewed research companion

The English and Chinese PDFs, proofs, protocols, compact numerical data, source code, model and archive identities, limitations and research skill are taken from the assessed Git commit. The two verbatim review files and the two packaging files are taken from the delivery commit. The assessed commit may be an ancestor of the latter. The root-level `review-package.zip` belongs to an earlier edition.

## From a Git checkout

Use Python 3.10 or newer and Git. Run the commands below from the repository root. Replace the two revision placeholders with commit IDs and supply the actual paths of the two reviewers' originals in the delivery tree. Existing source licences and attributions apply. For this Git export, the commits and files themselves are sufficient.

```text
python research/prospective-audit/build_review_package.py plan --assessed ASSESSED_SHA --delivery DELIVERY_SHA --check-available
python research/prospective-audit/build_review_package.py build --assessed ASSESSED_SHA --delivery DELIVERY_SHA --review research/prospective-audit/reviews/REVIEW_A.md --review research/prospective-audit/reviews/REVIEW_B.md
```

The first command stages frozen blobs temporarily, reproduces available tables and supplementary checks, and reports missing table inputs. It can also run before the reviews arrive. The second command requires the complete numerical replay and the two original review documents. Read their assessments in full. The builder records the original text, hashes and commits. It does not assign a review score. The default output is `research/prospective-audit/review-package.zip`. Use `--out PATH` to choose another unused destination. The builder never overwrites an existing destination.

## Inside an extracted copy

Start with `INDEX.md`. The full `PACKAGE-INDEX.json` lists every other member's SHA-256 and size, the source commit and Git blob (for each verbatim member), the core receipt and the output of each supplementary test. Run the following commands in the unpacked directory. Git, NumPy, a compiler, model weights and internet access are unnecessary.

```text
python research/prospective-audit/build_review_package.py verify
python -I -S -B -X utf8 verify_core_tables.py --tables
python research/prospective-audit/build_review_package.py repack --out ../recreated-review-package.zip
```

The first command checks member hashes and repeats all numerical checks. The second prints the entire core table set for the assessed revision. Its count and output digest are recorded in the index. The third reconstructs a ZIP from its verified members, opens it, extracts it into an empty directory, and repeats the checks there. ZIP entries have fixed order, permissions and timestamps. Repacking with the same Python and zlib produces the same ZIP bytes. File hashes and numerical output hashes can be verified across installations.

## Contents and scope

- The English and Chinese PDFs keep their assessed bytes even if the delivery tree has later edits. The source trees include manuscript TeX and bibliography, the project research skill, compact protocols, measured results, exact checks, and a frozen study history with reviewer questions. The two supplied reviewer originals are indexed separately.
- The core verifier checks signed numerical receipts and reproduces the tables. Supplementary commands cover two Qwen sampling layouts, Flash compressed counts, two interval readers, the 383-row first message, its retrospective six-file catalogue, the separate finite mathematical witness, and the October candidate pair. Each source script and its textual output can be found by path in the JSON index.
- The main study's compact real six-file trace covers 15 candidate pairs and 57 nonsingleton submenus. The mathematical witness verifies 255 submenus and 225 parameter regimes in its own construction. Both have their own in-package replay.
- The numerical evidence here is the compact research record. Complete model weights, full teacher archives, intermediate full candidate matrices and unrelated earlier ZIP editions are separate. Source URLs, upstream identifiers and hashes are preserved in the included study records. The original source distributors' terms continue to apply to their files. The physical native reruns that require those files are described in the corresponding study directories.


The newer companion includes the real public release record under `external-demand/sources/grouped-decisions/` within the study, the 16-block local switch and two-metric gate, the failed 32-block fixed-file transfer and all physical comparison receipts required by the core replay. The operator’s internal acceptance texts and per-token logs were not published. The 14.26 MB earlier edition and its historical full archive are distinct immutable releases.

The release files also reproduce the seven-model acceptance graphs, the 512-row mismatch-margin audit, rounding and paired-standard-error sensitivity on the external public table, and the charged inspection of a second full teacher archive. The complete private object directory retains licensed source inputs and `portable_objects.py` rebuilds their original layout; the compact package replays the reported tables without these large objects.
