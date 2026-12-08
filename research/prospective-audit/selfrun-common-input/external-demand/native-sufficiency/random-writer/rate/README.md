# Storage across evaluation lengths

For the same bounded native two-file decision, required randomized storage grows with archive length only up to a tolerance-dependent scale. With vocabulary width $V=248320$, public randomness and tolerance $\gamma$, the finite upper bound is the smaller of $16V+64$ bits per position and $620000/\gamma^2$ bits for the whole archive. It applies for one through 300 million positions and $0<\gamma\le1$ nat. With $H=V/2$ and $d=\min\{NH,\lfloor60.625^2/(768\gamma^2)\rfloor\}$, at least $d/(24\ln 2)$ bits are needed. The sharper finite-dimensional constants at 147,838 positions remain in the [original certificate](../random-lower/README.md).

The upper bound samples public row indices. From each row the writer draws one token with probability equal to its executed exponential weight divided by 1.01, filling unused probability with a dummy. An 18-bit index and 32-bit decoded log value suffice. The reader uses inverse-probability weighting on the two actual rounded products. A pairwise-independent row schedule with a transmitted seed also works without shared coins. The lower bound uses a two-logit menu with scores in exact multiples of $2^{-11}$. Replicating token pairs across or within a row varies the effective number of independent signs while preserving every row's native normalizer.

For arbitrary lengths the matching order holds at fixed width if the target is the exact average of the native row scores. The executable version separately accounts for binary64 aggregation. The theorem concerns worst-case expected excess for each fixed future pair. The numeric constants give no estimate of a real operator's disk bill. [Statement and proof](proof.tex) · [Arithmetic certificate](certificate.json) · [Physical native witness](dyadic)

Run `python -I -S -B check.py` in this directory for exhaustive small constructions, dyadic cost inequalities, the private row schedule and seven finite parameter examples. The inverse-square law has classical precedents for mean estimation and Gap-Hamming. [Jayram, Kumar and Sivakumar, Theorem 1](https://theoryofcomputing.org/articles/v004a006/)

## Comparisons chosen after reading the record

For a catalogue with at most M ≥ 2 members fixed independently of encoding coins conditional on the teacher and hidden from the writer, the minimax public-coin bit cost for every later subset is of order min{NV, γ⁻² log₂ M} on the same finite native domain. The subset may depend on the entire stored file. The lower bound already uses only the full-catalogue request. If the writer knows both files, one bit suffices for all subsets of that pair. The executable example has three independent groups, eight candidate files, two real-width rows and ten unused two-token slots. [Full proof](catalogue.tex) · [Physical receipt](catalogue-native.json) · [Geometric sketch precedents](../../../prior-art/STORAGE-COMPARISON.md)

Run `python -B catalogue_native.py` from this directory with the pinned native build dependencies. The code checks all sixteen row losses and all 255 nonempty subsets of the eight constructed files.

For a standard-library replay, run `python -I -S -B catalogue_check.py`. It binds the two native kernel digests, reconstructs the eight scores and every subset, and checks the lower-bound inequalities on 225 parameter combinations across saturation and rounding regimes.

For an arbitrarily long, possibly sharded table of known length, the same catalogue rate holds for the exact mean of the executable binary64 row scores. This version uses a whole-row sampling bound with width-dependent constant and excludes the final binary64 reduction.
