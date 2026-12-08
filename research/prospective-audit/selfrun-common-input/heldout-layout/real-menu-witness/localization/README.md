# How many compatible rows must change?

This retrospective calculation uses the six old LFM RFC pure bitmap files and three arrays that reproduce them. Each file consists of a fixed document header followed by two separately encoded rows. Selecting any available first row and any available second row retains every byte of the file. The resulting teacher is a collection of finite FP32 output rows.

Seven menus have the same source winner, ddd, and the same reversing action, dug. The remaining menu contains gdu, udg and ugd. In every crossing witness the source winner is the sole acceptable action on the source rows, and its opponent is the sole acceptable action on the recombination. The table shows the greatest regret immediately before and at the first crossing, in nat per position. Displayed upper endpoints are rounded up and displayed lower endpoints down.

| Unique reversal (menus) | Budget | Minimum changes | Preceding regret upper | Crossing regret lower |
|---|---|---:|---:|---:|
| ddd to dug (7) | Rows | 6 | 0 | 0.00026605 |
| ddd to dug (7) | Documents, independently chosen rows | 4 | 0 | 0.00081902 |
| ddd to dug (7) | Intact documents | 4 | 0 | 0.00081902 |
| ugd to udg (1) | Rows | 9 | 0.00002958 | 0.00031974 |
| ugd to udg (1) | Documents, independently chosen rows | 5 | 0 | 0.00047701 |
| ugd to udg (1) | Intact documents | 5 | 0 | 0.00047701 |

At the minimum intact-document budget the first seven menus use documents 08, 10, 11 and 12. The eighth uses 08 through 12. The complete curves, witnesses and both opponents' signed intervals are in [results.json](results.json).

For a menu winner $a$, opponent $b$ and position $i$, let $d_i(w)$ be the loss of $a$ minus the loss of $b$ when the teacher uses row $i$ of world $w$. Write $s$ for the source. At row budget $m$, the greatest signed excess of $a$ over $b$ equals

\[
\frac{1}{12}\left(\sum_i d_i(s)+\sum_{j=1}^{m} g_{(j)}\right),
\qquad g_i=\max_w d_i(w)-d_i(s),
\]

where the gains are sorted in decreasing order. Each selected row can realize its own maximum. Any assignment to at most $m$ rows has total gain at most the sum of the $m$ largest gains. For independently chosen rows in a changed document, sum the gains of its two rows before sorting the six documents. For a document taken intact from one world, maximize the two-row sum over that common world before sorting. Maximizing across both opponents and zero gives regret against the best of all three candidates.

Each such extremum is a maximum of sums of the input contrasts and is increasing in every input. Repeating the optimization at the lower and upper contrast endpoints therefore encloses the extremum, including changes in the order of gains. Rational arithmetic in the replay treats the stored binary64 endpoints as exact. The maximizing assignment for the lower endpoint supplies a physical witness. Each result records the changed rows and documents at the first crossing and the acceptable actions on both sides. Counts and minimality refer to these three explicit row alternatives. The construction does not exclude other same-record rows capable of a reversal with a smaller change.

The script below independently reconstructs the source and two physical alternatives from `../recipes.json`, binds the previous full-file verification, and encloses each row contrast using directed reductions and the audited exponential and log enclosures in `../verify.py`. Its mean contrasts must overlap the independent earlier panel loss enclosures. The second script needs only the standard library and compact JSON records. It checks all 81 three-world assignments of a four-row example and independently verifies every full-size endpoint by dynamic programming.

```powershell
$p = "research/prospective-audit/selfrun-common-input/heldout-layout/real-menu-witness/localization"
& ../qeval-env/Scripts/python.exe "$p/rows.py" --lock 1e94b1836248d87592884d9c590115f907c62f8e --out "$p/rows.json"
python "$p/replay.py" --out "$p/results.json"
python "$p/enumerate_all.py"
```

The last command explicitly enumerates all 531,441 row-label assignments for each endpoint and each of ten distinct directed opponents. Its 10,628,820 signed sums use exact integers on a common dyadic scale. Maxima at every row and document budget agree with the sorted-gain calculation.
