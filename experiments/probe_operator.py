"""Controlled uniform rounders with the same one-coordinate marginals."""
import numpy as np

LAYOUTS = np.array([
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 1, 1, 1],
    [0, 1, 0, 1, 0, 1, 0, 1],
    [0, 1, 1, 2, 3, 0, 2, 3],
    [0, 1, 2, 3, 4, 5, 6, 7],
], dtype=int)


def query_pairs(engine, rng):
    layout = LAYOUTS[engine]
    n = 8192
    out = []
    for i in range(8):
        for j in range(i, 8):
            phases = rng.random((n, max(layout)+1))
            up = (phases[:, layout[i]] > .5).astype(int)
            if i != j:
                up += phases[:, layout[j]] > .5
            # Uniform logit step ln(10), nine choices, pinned target.
            individual = np.log(9.0 + 9.0*up)
            out.append([i, j, n, individual.mean(), individual.std(ddof=1)/np.sqrt(n)])
    return out


def observe(z, y, h, engine, rng, n=128):
    """Direct sums in phase bins. Each of four replicates uses fresh phases."""
    layout = LAYOUTS[engine]
    n_groups = int(max(layout)) + 1
    a = z / h
    floors = np.floor(a)
    crossing = 1.0 - (a - floors)
    maximum = z.max()
    low = np.exp(h*floors - maximum)
    delta = low * np.expm1(h)
    clean = np.log(np.exp(z-maximum).sum())
    rows = []
    for _ in range(4):
        total = np.full(n, low.sum())
        target_delta = None
        for group in range(n_groups):
            # Independent random offsets and permutations give uniform independent
            # group phases for each draw. Shared lanes use exactly the same phase.
            ordered = (np.arange(n)+rng.random())/n
            perm = rng.permutation(n)
            changes = np.zeros(n+1)
            for lane in np.flatnonzero(layout == group):
                indices = np.searchsorted(ordered, crossing[lane::8], side="left")
                changes += np.bincount(indices, weights=delta[lane::8], minlength=n+1)
            total += np.cumsum(changes[:-1])[perm]
            if layout[y%8] == group:
                rounded = h*(floors[y]+(ordered[perm]>=crossing[y]))
                target_delta = rounded-z[y]
        change = np.log(total)-clean
        rows.append((change.mean(), (change-target_delta).mean()))
    return np.asarray(rows)
