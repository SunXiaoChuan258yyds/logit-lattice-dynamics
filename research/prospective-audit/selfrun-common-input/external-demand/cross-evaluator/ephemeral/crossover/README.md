# Purchase and RAM conversion on the same positions

A single randomized crossover repeated both scoring implementations on both frozen sets of positions. The first frame consists of four positions in each of 16 archive chunks. The second consists of 16 four-position blocks in chunk 147. Its positions are disjoint from the first frame, which also includes chunk 147. All 32 blocks include the same six real candidate files. The original per-row-file implementation and its earlier negative measurements remain available in the parent directory. The protocol was committed at `de0878046e5b6fc37e06a7a69c8fd1095743f9be` before this run.

The table reports native direct score time minus the cost of the first persistent purchase, including conversion, writing, reading and scoring. Each cell shows the count of positive blocks out of 16 and the median saving in milliseconds. Each block contributes its median paired difference over the three shuffled repetitions. The last column subtracts the legacy saving from the new saving on each matched block.

| Position frame | Six-file request | Legacy first purchase | New first purchase | New minus legacy |
| --- | --- | ---: | ---: | ---: |
| 16 chunks | Shared | 0/16, −4.455 ms | 16/16, +4.489 ms | 16/16, +9.452 ms |
| 16 chunks | Separate | 0/16, −8.717 ms | 16/16, +7.496 ms | 16/16, +17.147 ms |
| Chunk 147 | Shared | 0/16, −3.166 ms | 16/16, +4.753 ms | 16/16, +7.794 ms |
| Chunk 147 | Separate | 1/16, −5.820 ms | 14/16, +8.921 ms | 16/16, +12.356 ms |

Under both position frames and both access modes the median purchase saving changes sign across implementations. The legacy path uses per-row reads and writes and the original score wrapper. The new path uses coalesced range reads where positions permit them, a four-row service file and direct calls to the same compiled C scorer. Each distributed block needed four spans. Of the chunk-147 blocks, 13 needed one span and three needed two. These are changes to a bundle of operations. Their individual contributions are unresolved.

For sensitivity, each new block can use its faster direct control (view or aligned copy), chosen by the median of three repeats. The resulting direct-minus-purchase saving is positive on 16/16 distributed shared blocks (+4.405 ms), 14/16 distributed separate blocks (+7.434 ms), 15/16 within-chunk shared blocks (+4.770 ms) and 13/16 within-chunk separate blocks (+8.861 ms).

For a single shared six-file request, direct-minus-transient (convert to RAM and score, with no write) was positive in 16/16 blocks in each frame, with median savings of 7.694 and 8.182 ms respectively. Purchase-minus-transient was positive on 14/16 and 15/16 (+3.107 and +2.847 ms). With three fresh pairs the transient conversion beat the faster direct control on 1/16 distributed and 5/16 within-chunk blocks. With six fresh requests it won on 0/16 in either frame. This three-pair result varied from the previous single-chunk timing. The two-batch and returning-batch results, including all comparisons with already-paid service, are in `summary.json`.

These requests replay access patterns on warm local storage. They establish neither paid customer traffic nor independent document replicates for the 16 chunk-147 blocks. The machine used one logical CPU for scoring, and its aggregate busy fraction during the crossover was 0.305. All 9,216 legacy and 69,120 new candidate-row scores matched the twelve registered binary64 fields. Legacy readers shared their measured writer charge within each repetition. The legacy writer was timed writing fresh service bytes in the same per-row layout as in the original study; as in that study, readers opened the matching registered files. The new initial purchase reread its own newly written four-row file.

Run `python -I -S -B -X utf8 replay.py` in this directory for a model-free numerical replay. It checks the position frames, seeded schedule, reference byte accounting, score digests against all six score files, and every summary number. `compare.py` reruns the physical timing on the Windows research host with its pinned native oracle and raw candidate outputs. The timing command requires the output filename to be free. The raw measurement SHA-256 is `bf3d19b695177516d77dd05046cb9421121bee1608042fd1eac6cc4ed323bd35`.
