# An informed writer for every legal deployment menu

Before the draw the writer knows three labeled classes of possible files. Each subsequent menu contains one file per class. Assume the writer can obtain the dense teacher and evaluate every candidate on the agreed panel. A fixed public priority order independent of the menu resolves ties. Once the writer orders the candidates by increasing mean forward KL, the first candidate present in a menu is its winner.

| Generator | Candidate files evaluated | Possible menus | Different strict winner tables | Fixed-length bits | Physical bytes |
|---|---:|---:|---:|---:|---:|
| Smol, three classes of seven | 21 | 343 | 475,669,750,908,217,575 | 59 | 8 |
| Qwen, three classes of five | 15 | 125 | 40,966,916,583 | 36 | 5 |

The bit counts are optimal over arbitrary strict orders with known labeled classes. They give upper bounds for the two particular GGUF catalogs, whose attainable orders may be fewer. The byte costs assume shared candidate identities, menu grammar, panel and codebook. With twelve passages the informed writer needs the outputs of 252 Smol or 180 Qwen candidate/document evaluations when computed separately without reuse, in addition to the common teacher. The transmitted table answers queries on that same panel. Separate scopes such as per-document rankings would require their own treatment.

After the census forecast lock, the writer read the archived dense arrays, independently ranked the candidates by mean cross-entropy, and wrote these messages. Decoding the physical files recovered the unique dense winner on every menu. In each comparison the winner's outward upper KL bound was below every rival's lower bound. The source forward seconds sum the document timings from the original captures. The NPY byte counts include their headers. [Writer and decoder receipt](records/informed-writer.json)

| Generator | Payload in hexadecimal | Menus verified | Teacher NPY bytes read | Candidate NPY bytes read | Candidate forward seconds |
|---|---|---:|---:|---:|---:|
| Smol | `060075ca6cb5ce5b` | 343/343 | 4,718,720 | 99,093,120 | 51.49 |
| Qwen | `032cfccf34` | 125/125 | 14,585,984 | 218,789,760 | 93.31 |

## Counting and indexing the tables

For any nonempty classes, inspect all menus containing a fixed candidate. It wins all of them exactly when it precedes every candidate in the other classes. Indeed, any earlier candidate from a different class can be included with it. Consequently the winner table identifies precisely the first consecutive run of a single class in the global order, as an unordered labeled set. Remove that set and restrict to the remaining menus. Repeat until a class empties. The next run must have a different class from its predecessor. Conversely, any sequence of nonempty labeled runs satisfying these rules is realized by a total order. Choose any order within each run and append the unused vertices. Every menu meets a removed run, since one class was exhausted. Its first such run contains exactly one of its candidates. This proves the bijection.

Let $n=(n_1,\ldots,n_d)$ be the remaining sizes and let $j$ be the previous class, with $j=0$ initially and classes numbered from $1$. If some $n_i=0$, set $H(n,j)=1$. Otherwise the bijection gives

$$
H(n,j)=\sum_{i\ne j}\sum_{s=1}^{n_i}\binom{n_i}{s} H(n-s e_i,i).
$$

Order the next run first by its class, then by its size, then by the lexicographic order of its labeled subset. Each such subset admits exactly $H(n-se_i,i)$ suffixes. Skipping these intervals defines mutually inverse rank and unrank operations with consecutive ranks from $0$ through $H(n,0)-1$. Distinct tables differ on some query, so a deterministic exact decoder requires at least one codeword per table. Writing the rank in big-endian bytes attains the smallest fixed physical length. High padding bits are zero, and the decoder rejects unused codewords.

There is an independent count by inclusion and exclusion. Write $F(n)=H(n,0)$. Every table has at least one candidate that wins all menus containing it. Two such candidates from distinct classes cannot coexist. If a nonempty specified subset of one class all have this property, the residual table is unrestricted: prepend that subset to any order on the residual candidates. With the same boundary value one obtains

$$
F(n)=\sum_i\sum_{s=1}^{n_i}(-1)^{s-1}\binom{n_i}{s}F(n-s e_i).
$$

In the hypergraph whose edges are the legal menus, an edge records its winner as head. All heads of a strict preference order are acyclic. Conversely, imposing the requirement that each head precedes every other vertex of its edge defines a directed acyclic graph; a topological order recovers the headings. Counting acyclic hypergraph headings has a general reciprocity formula. Here the complete multipartite menu structure yields the explicit enumeration and compressor. [Rehberg, Theorem 21](https://www.combinatorics.org/ojs/index.php/eljc/article/download/v29i4p36/pdf/#page=24) · [Aval, Karaboghossian and Tanasa, Theorem 24](https://www.combinatorics.org/ojs/index.php/eljc/article/view/v27i1p34)

## A fixed candidate family attaining the worst case

On $N$ tokens, give candidate $i$ logit $\beta>0$ on token $i$ and zero on all other tokens. Its forward KL from teacher $p$ equals a common term minus $\beta p_i$. For any permutation $i_1,\ldots,i_N$, take

$$
p_{i_r}=\frac{2(N+1-r)}{N(N+1)}.
$$

These probabilities sum to one and realize the prescribed strict order. Adjacent losses differ by $2\beta/[N(N+1)]$. One fixed choice $\beta>\gamma N(N+1)$ makes every suboptimal choice cost more than $2\gamma$. Thus two different tables cannot share a deterministic message at tolerance $\gamma$. Even a randomized decoder of that common message must assign probability at most one half to at least one of the two different winners on a distinguishing menu, so one teacher has expected excess exceeding $\gamma$. This is a worst-case construction on one common candidate family as the teacher varies.

## Reproduction

Run `python -B menu_code.py` for independent counts by both recurrences, full permutation checks on eight small catalogs through seven candidates (including an empty class and a single class), and all-menu checks of two orders at both application sizes. In Python, `encode(groups, ordered_ids)` returns bytes. Both list-of-lists and ordered label-to-list mappings are accepted. `decode(groups, payload)` returns the winner of every menu keyed by the candidate tuple in shared class order.
