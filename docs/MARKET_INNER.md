# Which choices are consistent with the stored teacher?

The primary teacher, positions, byte cap, five deployments and tolerance of $1/10000$ nat per token are fixed in the [market protocol](MARKET_PROTOCOL.md). The [alignment addendum](MARKET_ALIGNMENT.md) specifies a second teacher on the same positions. The CPU BF16 and external teachers are scored against the same five CPU candidate streams. The secondary results give all 840 paired position-by-candidate KL values, both mean rankings and the changes in all ten pair gaps. A local BF16 comparison controls the inference backend on these inputs. The inputs were also used in the earlier public Qwen benchmark.

## What the packet reveals

On each row the writer keeps 512 valid-vocabulary IDs in descending teacher-logit order (ascending ID breaks ties). For the $j$-th head token it stores $t_j=\lfloor 2^{40}p_j\rfloor$. Each little-endian record is a 32-bit ID followed by a 64-bit unsigned integer. Each row occupies 6,144 bytes. The 168 rows are in the order in the corpus manifest, then the eight registered positions of each case. The reader receives all candidate logits. Replaying a case fixes the true independently archived teacher on all eight positions.

For candidates $a,b$ with logits $z_a,z_b$ and partition functions $Z_a,Z_b$, their forward-KL difference on a row is

$$
D_{ab}(p)=\sum_v p_v(z_{bv}-z_{av})+\log Z_a-\log Z_b .
$$

The following two constructions supply realizations of this contrast. A different candidate pair can require a different completion. For one fixed pair, separate row choices can be assembled under the stated independent-row model.

## Positive categorical completions

Give all probabilities denominator $H=2^{51}$. In stored head order $j=0,\ldots,511$, assign numerator

$$
h_j=2048t_j+1536-2j .
$$

The offsets range from 1536 down to 514. Each mass is strictly inside its original bin, and $h_j>h_{j+1}$ even for consecutive equal ticks. For each tail ID allow any integer numerator from 1 through $h_{511}-1$. Writing $n$ for the tail size, the family exists exactly when $h_{511}-1\ge 1$ and

$$
0\le H-\sum_j h_j-n\le n(h_{511}-2).
$$

This is checked with integer arithmetic. Starting from all tail numerators equal to one, allocate the remaining units to successive largest contrast coefficients up to the cap. The reverse order gives the minimum. Exchanging mass from a smaller coefficient to a larger one proves maximality. At a vertex at most one tail coordinate is strictly between the two bounds. All masses sum to one, all tokens have positive mass, the head is strictly above the tail, and encoding the completed distribution recovers the ordered IDs and integer ticks. Real logits $\log p_v$ realize it. This construction alone gives no guarantee of FP32-representability. When a row has no such completion, its original teacher still provides an attainable witness. The row and failed capacity condition are reported.

## Alternative FP32 logits with the same bytes

Let $w$ be the external FP32 reference vector and $c$ its 512th logit after sorting. Freeze every coordinate with $w_v\ge c$, including omitted coordinates tied at the boundary. Permute only the FP32 values at positions with $w_v<c$. The head IDs, their tie order, their exact logits and the multiset of all valid logits are preserved. Hence the mathematical softmax partition and the head probabilities and floors are identical. Padding is copied unchanged. Among these assignments, matching the largest movable logits to the largest $z_{bv}-z_{av}$ maximizes $D_{ab}$ by the rearrangement inequality. Reverse matching minimizes it. The original assignment is allowed even when there are no movable coordinates.

One paired demonstration holds the original dense winner $a$ and runner-up $b$ fixed, with ties broken by candidate name. Every row of a single alternative panel uses the maximizing assignment for this *same pair*. The coefficient difference is represented by the two binary64 parts of an error-free TwoSum of the widened FP32 inputs. Lexicographic sorting of these parts resolves otherwise rounded ties. Equal values and equal coefficients use stable order in the original valid-vocabulary coordinate sequence. Reapply the physical writer to the original and the alternative FP32 array on every row and require byte identity with the stored record. Score all five candidates on both complete panels, and report both rankings and the certified status of $D_{ab}$ relative to $\pm1/10000$. Each witness row records its original and permuted SHA-256 over the complete little-endian FP32 vector, its packet hash and the number of changed coordinates. These hashes and the deterministic permutation reconstruct the alternative without storing a second logits archive. It is a constructed array, with no claim that another neural network produces it.

## Exact search over case subsets

For an opened row use a verified lower and upper bound for the realized gap. Intersect this implementation's calculation with the independently computed replay enclosure. On an unopened row, the primary box gives an upper bound $U_{ab}$ on the greatest possible gap. A *lower* bound $L_{ab}$ on that same supremum follows by evaluating any feasible witness for this ordered pair. In particular, use a lower numerical bound at the maximizing witness, and negate an upper numerical bound at the minimizing witness for the reverse pair. The original logits are always a permitted witness. The categorical and FP32 families give separate lower bounds. Their rowwise maximum is also available for independent categorical teachers.

For a fixed candidate, an unread case contributes its eight corresponding bounds. An opened case contributes the eight bounds on the actual rows. Add the contributions for each rival and compare with $168/10000$. If every upper sum passes, that subset certifies the candidate. If any lower sum exceeds the threshold, there is an allowed completion violating its guarantee. A different rival and witness may refute each possible candidate. The claim tested is the existence of **one fixed action valid for every compatible teacher**. The label does not require a single completion to defeat all five actions simultaneously.

The search considers all $2^{21}$ case subsets for each candidate. Minimize first over subsets meeting the necessary bounds, and again over subsets satisfying the sufficient bounds. This brackets the smallest certificate possible on the realized panel. The retrospective search knows what each replay would reveal. An online reader does not receive those values in advance. A coinciding lower and upper count proves optimality in the reported information model. Separate results cover independently chosen FP32 logit rows and independently chosen categorical distributions. Constraints imposed by the original neural network and by shared inputs can restrict both models further.

## Numerical direction and reproduction

The implementation uses the verified exponential approximation and log-partition intervals from the primary scorer. Fixed dyadic weights are exactly representable in binary64. Each dot-product term traverses at most $\lceil\log_2 V\rceil$ pairwise additions. Let $u=2^{-53}$, and $M=1+\max|z_a|+\max|z_b|+\max|\log Z_a|+\max|\log Z_b|$, using the larger absolute partition endpoints. The allowance $(48+4\lceil\log_2 V\rceil)uM$ covers forming the contrast, multiplying weights, pairwise summation and combining the head, tail and partition terms. Exact FP32 input magnitudes, a convex combination of total mass one, and the factor in this allowance cover signed cancellation in absolute error. For real or permuted softmax weights the code adds $(2r+V e^{-510})M$, where $r$ is the error radius returned by the certified softmax. Clipped coordinates have total true mass at most $Ve^{-512}$. Interval endpoints are rounded outwards. At a feasible maximum the lower endpoint is retained. At a feasible minimum the upper endpoint is retained. Small coefficient-rounding errors do not invalidate feasible witnesses.

Before aggregating, lower bounds are rounded down and upper bounds up to multiples of $2^{-40}$ using exact binary64 integer ratios. This introduces less than $2^{-40}$ nat per token on either side of an averaged bound. Case aggregation and exhaustive subset comparisons use exact integers with an overflow guard. The materiality decision for the paired witness uses exact integer comparisons with the rational threshold. Per-candidate KL values and rankings are ordinary binary64 evaluations. The source files distinguish these from the interval evidence.

Run the synthetic checks with `python experiments/market_sensitivity.py --self-test`. After completing the primary capture and scoring, run `python experiments/market_sensitivity.py --root build/q35-market --scores results/market --out results/market`. The script checks the capture and teacher hashes, physical packets, primary scores and full-read contrasts, and produces `sensitivity-scores.csv`, `attainable-bounds.csv`, `fp32-witness.csv` and `sensitivity.json`.
