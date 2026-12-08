# When is a paid reference inspection worth performing?

Fix the workload, storage boundary, starting inventory and number $K$ of separate compulsory reads before sampling. Every statement below conditions on the complete finite archive and any fixed model outputs. The randomized choice of positions supplies the probability. Scoring candidates never enter the sampling equations. Existing public scores supply the historical workload count only. A question answered by an existing score table has zero extra reference demand.

## Inventory and the two-pass competitor

Let $Q$ be the size of the current stock and $E$ the size of one exact score-preserving alternative. A decision to convert during compulsory scan $j$ streams that scan from the current stock, writes $E$ once and reads it on all remaining scans. Compared to always retaining the stock, converting at the first scan changes application traffic by
\[
 G=K(Q-E)-Q.
\]
Counting the alternative's bytes in memory on the first required pass reveals $E$ exactly. If a second pass exists, the operator can write on that pass only when it pays. The resulting saving is $L=(((K-1)(Q-E)-Q))_+$, taking $L=0$ when $K=1$. This waiting policy pays no extra *file bytes* for its inquiry; it still incurs the measured CPU time of canonicalization and counting. A price per CPU second cannot be inferred from byte totals.

Put $\Delta=Q-E$ and $W=G_+-L$. If the available action set is retain or convert, the oracle with free knowledge of $E$ gains $G_+$. On a positive purchase, the cost of waiting is
\[
 W=\min\{\Delta,K\Delta-Q\};
\]
on an unprofitable or tied purchase $W=0$. Indeed $G-L$ equals $G$ when the second pass cannot pay for conversion and equals $\Delta$ when it can. Consequently **an early purchase beats exact waiting after a pilot bill $c$ if and only if $\Delta>\max\{c,(Q+c)/K\}$**. This criterion can reverse a decision based on $G>c$ alone. When $\Delta>0$, even a perfect pilot can recover at most $\Delta$ bytes from earlier access. A separate compulsory-read boundary must be justified to bill $Q$ for offline conversion.

For outcomes $a\in\{\text{retain},\text{early},\text{wait}\}$ use $g(a)=0,G,L$ respectively. Each realized signed gain versus waiting is $g(a)-c-L$, and absolute loss relative to the binary oracle is $c+G_+-g(a)$. Explicitly, a harmful early purchase loses $c+(-G)_+$; retaining loses $c+G_+$; falling back to exact waiting loses $c+W$. Report these numbers even after an abstention. A zero-pilot policy that already chooses the optimal endpoint beats every paid policy by at least the audit's bill on that archive. No decision rule can offer uniformly positive improvement over both zero-pilot endpoint policies.

## A finite-population certificate with endogenous costs

An indexed NKARCH1 file contains $N$ complete length-framed packets. For named inventory, let $e_i$ be the byte length actually produced by the existing canonical encoder for row $i$; its raw fallback gives $13\le e_i\le U$. Write $E=C+\sum_i e_i$ with known framing $C$. The rule also observes the real full-packet read charge $q_i$, which can be correlated with $e_i$. Draw a simple random permutation of row IDs independent of the archive. All costs through draw $j$, including setup and previously observed packet sizes, are measurable at that draw. No independent or identically distributed row model is assumed.

Consider the true sum $T$ and conditional mean $\mu_j(T)=(T-\sum_{i<j}e_i)/(N-j+1)$. Conditional on earlier draws, the next packet's expectation equals $\mu_j(T)$. For a fixed fraction $\lambda=0.9$, form two capital processes by multiplying respectively by
\[
 (1-\lambda)+\lambda\frac{U-e_j}{U-\mu_j(T)}
 \quad\text{and}\quad
 (1-\lambda)+\lambda\frac{e_j}{\mu_j(T)} .
\]
At a forced endpoint use factor 1. Each process for the true $T$ is nonnegative and has conditional expectation equal to its preceding value. Ville's inequality bounds by $1/40$ its probability of ever reaching 40. A union bound gives a single simultaneous event of probability at least 0.95 covering both directions throughout the sample, independently of its stopping time. This construction is a fixed betting fraction specialization of standard finite-population capital inference. [Waudby-Smith and Ramdas, 2024, Section 5.2 and Theorem 4](https://doi.org/10.1093/jrsssb/qkad009).

At any look the first product increases with its hypothesized total on the feasible interval; the second decreases. Hypotheses outside the support interval implied by the observations and unsampled bounds can be discarded deterministically. Thus it suffices to evaluate the first at $Q-C-\max\{c,(Q+c)/K\}$ and the second at $Q-C-Q/K$. On the simultaneous event, a corresponding crossing proves respectively a positive paid advantage over waiting or strictly unprofitable early purchase. These thresholds can depend on the observed billing history since the event concerns the fixed **true sum** before any threshold is chosen. No extra test is needed for the realised bill. If both cross, the procedure waits. Distinct inventories, archives or workload counts are individually covered by the registered guarantee. If they reuse exactly the same SRS history and $E$, their true-total event can also be shared for all such thresholds. A guarantee for selecting a new archive after opening its cache would require a separate joint model or multiplicity control.

A one-sided mistake on an unprofitable archive has probability at most $1/40$ at any time. If $c_{\max}$ bounds every bill, then on that archive the expected regret to retention is at most $c_{\max}+(-G)/40$. On a profitable archive a false retain has probability at most $1/40$, while abstention and any paid early decision remain charged in full. Unlike classification coverage, a positive *expected* net saving needs the costs and the error/abstention opportunities. For example, with action probabilities $p_b,p_r,p_w$, the exact expectation versus waiting is $p_b(G-L)-p_r L-\mathbb E c$. There is no positive distribution-free lower bound on that expression over all finite archives. Using a stronger 99.9% guarantee still need not buy enough traffic to pay a seek, a first read or cpu time.

## What a bounded pilot cannot determine

Fix two possible inventories whose setup metadata, inclusive size $Q$ and addresses agree, and suppose the observed per-row results differ on $d$ of $N$ positions. Couple the two archive inspections with the same random permutation and any common policy coins. With probability
\[
 p_0=\frac{\binom{N-d}{b}}{\binom{N}{b}},
\]
none of their first $b$ inspected positions differ. On that event every stopped path of a capped policy yields identical observations and action. If the first inventory has $G_+^{(1)}>0$ and the second has $G^{(2)}<0$, let $a=-G^{(2)}$ and $v=W^{(1)}$. The wait action has oracle loss $v$ in the first world and zero in the second, and an early purchase has loss zero in the first and $a$ in the second. Retaining cannot improve this trade. Therefore the worst of the two expected regrets before billing is at least $p_0av/(a+v)$, for $a,v>0$. To see this, if the conditional early-purchase probability is $u$, the two regrets are at least $p_0a u$ and $p_0v(1-u)$; minimize their maximum. A policy required to return a strict correct endpoint with error at most $\alpha$ in each world cannot have abstention probability below $p_0-2\alpha$ in both worlds. With no abstention one needs $p_0\le2\alpha$. Detecting one unseen exceptional row with 95% probability requires at least $0.95N$ draws. The formulas concern random access to rows with no other side information; a free exact value of $E$, a cached per-row canonical directory or an equal-$Q$ pair incompatible with the deployment assumptions changes the experiment.

The physical test uses the upstream scalar writer with vocabulary 8,192. Two teacher logit rows give the same 16-bit word payload and the same full-packet length of 14,055 bytes. The scale and minimum differ. Their canonical packets are 35 and 14,055 bytes. Construct 1,000 one-position chunks with a common token table, $Q=14,071,133$ and $K=3$. Replacing one row in the archive with 334 short canonical packets changes $G$ from $-23,093$ to $+18,967$ bytes. A 256-row uniform inspection misses that replacement with probability $93/125$ and has worst expected oracle regret at least 7,747.87 bytes even before pilot billing. Both complete files have the same size, row offsets and length vector. A checksum of course distinguishes the files. It is used here only for integrity and is excluded as a predictive side channel in this two-world lower bound. A free catalog mapping a known digest to the canonical size would settle that known instance without a probe. [Executable physical witness and exact small-population checks](independent-checks.json).

The finite-population certificate applies to every valid archive. The physical lower witness uses native-codec-reachable row inputs; it does not assert that two particular neural model weights or public customers attain its regret. The experiment on model-produced public output separately tests practical usefulness.

## Obtaining the observations

- With known packet offsets, retrieving one observed $e_i$ reads the complete length-framed packet $q_i$, decodes it, obtains its target from the token prefix and runs the production canonicalizer. A virtual random byte does not cost one byte when the packet owns the compression state.
- A variable-length full NKARCH1 archive has no intrinsic random row index. A seekable file can be indexed without consuming packet bodies: read the 29-byte signature/header, seek past its token table, and issue $N$ four-byte length reads and $N$ packet-body skips. The implementation writes and rereads the $40+8(N+1)$-byte offset directory, and reports seek count and elapsed time. This is application-level accounting. Remote round trips and filesystem page reads can make it unattractive. A stream-only archive requires a full traversal to build an index; since $W<Q$ for a positive-size $E$, that extra full traversal by itself cannot amortize against the waiting policy.
- The published raw object has fixed-width rows, so byte ranges need only its header, full token table (the tested implementation), and the probed complete rows. Acquisition of the full lossless stock or an index for a hypothetical existing installation is charged separately. The provider's access telemetry and actual cold-read counts are unavailable.
