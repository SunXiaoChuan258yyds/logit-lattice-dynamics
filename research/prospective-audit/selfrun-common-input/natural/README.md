# Reproduce the natural-passage results

Run from this directory. A clean checkout contains the 24 passages, sealed decisions, row maps, packet manifests and 96 per-position measurements for the two families. Each position has three forward KL values, three observed next-token NLL values and three outward pairwise KL-difference intervals. The vocabulary-wide arrays stay in the capture workspace.

```sh
python -B replay.py
python -B replay.py --output natural-recalculated.json
```

The first command recomputes the four primary three-file decisions, 48 document decisions, first certified widths, every preregistered prediction, teacher bytes and all 1,248 certification attempts across scopes, menus, tiers and methods. It checks them against the released summary. The second also writes the per-method, per-document values into a new local file. The 95% fixed-choice intervals use NumPy to draw 12 books with replacement 10,000 times at seed 492711. Each draw keeps the two paragraphs, both positions per paragraph and both families together. The bootstrap holds the full-panel winner and each proposed candidate fixed.

With only the Python standard library, run `python -S -B replay.py --no-bootstrap`. With the twelve cached full texts, `python -B replay.py --source-dir PATH_TO_GUTENBERG_TEXTS` additionally verifies each full-text SHA-256 and repeats the registered paragraph selection. The source directory contains `pg11.txt`, `pg1342.txt` and the other ten files named in `sources.json`.

| Evidence | SHA-256 or Git commit |
|---|---|
| Registered texts, selector and prediction protocol | `4e6784168d98e47911efd0a04fcf210fb7ee8355` |
| Book roster, downloaded full-text hashes and paragraph identities in `sources.json` | `f71fcf0d0049574e1c52838aa7b05b0a1bebcbfbdd8990e1cceb8b535251676d` |
| Four packet-only forecasts and physical packet / row manifests | `59adf75a8a617c48cf317851d296c8a42c10e9ee` |
| Compact data in `records/position-risks.json` | `5f4f73df626074f28f8e712f9cd87c49af4f39483c40ab2272416967cd866c5f` |
| Full working-disk reveal in `dense-audit.json` | `044d0c7038bc878c2c94588994b5e2d088753ebc4f03ba98e811b943a0661300` |

The compact replay takes the recorded position-level measurements as input. The native logits permit a separate check of those measurements. With the original natural capture workspace and project dependencies, run `python -B reveal.py --work PATH_TO_NATURAL_CAPTURE --prediction-commit 59adf75a8a617c48cf317851d296c8a42c10e9ee`. This route authenticates the four sets of locks, recorded weight identities, row IDs and capture hashes before opening the arrays. It recomputes KL, NLL and dense difference enclosures. The release check also independently normalized all 16 capture arrays and reproduced the archived KL and NLL measurements to within `1.1e-13` nat on these data. Per-model capture hashes are in `records/captures.json`.

