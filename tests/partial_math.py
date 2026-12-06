"""Independent small-box checks of partial readback and adaptive query widths."""

from functools import lru_cache
from itertools import combinations, product

import numpy as np


def loss(p, e, quadratic):
    if quadratic:
        return np.sum(p*(e-p@e)**2)/2
    return np.log(p@np.exp(e))-p@e


def completion(p, t, read, d, quadratic=False):
    """Enumerate every face. At a face-interior extremum free entries coincide."""
    unread = np.flatnonzero(~read)
    values = []
    for face in product((-1, 0, 1), repeat=len(unread)):
        x = d.copy()
        x[unread] = np.array(face)*t[unread]
        fixed = read.copy()
        fixed[unread] = np.array(face, dtype=int) != 0
        if np.any(~fixed):
            if fixed.any():
                weights = p[fixed]/sum(p[fixed])
                level = (weights@x[fixed] if quadratic
                         else np.log(weights@np.exp(x[fixed])))
            else:
                level = 0.
            if np.any(abs(level) > t[~fixed]+1e-14):
                continue
            x[~fixed] = level
        values.append(loss(p, x, quadratic))
    return min(values), max(values)


def test_completion_and_worst_readings():
    rng = np.random.default_rng(61948)
    for k in range(2, 6):
        for trial in range(7):
            p = rng.dirichlet(np.ones(k))
            t = rng.uniform(.02,1.6,k)
            if trial % 3 == 0:
                t[trial % k] = 0.
            read = rng.random(k) < .5
            read[0] = True
            endpoints = []
            for sign in (-1,1):
                pair = completion(p, t, read, sign*t)
                endpoints.append(pair[1]-pair[0])
            for coefficients in product((-1.,-.28,.51,1.), repeat=sum(read)):
                d = np.zeros(k)
                d[read] = np.array(coefficients)*t[read]
                lo, hi = completion(p, t, read, d)
                assert hi-lo <= max(endpoints)+2e-13
                s, A = sum(p[read]), p[read]@np.exp(d[read])
                c = np.log(A/s)
                L = s*c-p[read]@d[read]
                u = t[~read]
                h = lambda z: np.expm1(z)-z
                U = L+p[~read]@np.maximum(h(-u-c),h(u-c))
                assert L <= lo+2e-13 and hi <= U+2e-13
                # Independently solve the scalar clipped optimality condition.
                left, right = min(d.min(),-max(t)), max(d.max(),max(t))
                for _ in range(54):
                    mid = (left+right)/2
                    fitted = np.clip(mid,-u,u)
                    if np.exp(mid) < A+p[~read]@np.exp(fitted):
                        left = mid
                    else:
                        right = mid
                x = d.copy()
                x[~read] = np.clip((left+right)/2,-u,u)
                assert abs(loss(p,x,False)-lo) <= 3e-13


def query_game(labels, values, blocks, m):
    """Solve finite full-information minimax game by exhaustive backward induction."""
    @lru_cache(None)
    def worst(rows, available, remaining, adaptive):
        ix = np.asarray(rows)
        if not remaining:
            return np.ptp(values[ix])
        candidates = []
        for j in available:
            observations = labels[ix][:,blocks[j]]
            outcomes = np.unique(observations, axis=0)
            other = tuple(b for b in available if b != j)
            if not adaptive:
                # The next query follows the predetermined ordering.
                other = other[:remaining-1]
            candidates.append(max(worst(tuple(ix[np.all(observations == d, axis=1)]),
                                        other,remaining-1,adaptive) for d in outcomes))
            if not adaptive:
                break
        return min(candidates)
    rows = tuple(range(len(values)))
    all_blocks = tuple(range(len(blocks)))
    best_fixed = min(worst(rows,selected,m,False) for selected in combinations(all_blocks,m))
    return best_fixed, worst(rows,all_blocks,m,True)


def test_query_game():
    rng = np.random.default_rng(156)
    labels = np.array(list(product((-1.,0.,1.),repeat=4)))
    for i in range(12):
        p = rng.dirichlet(np.ones(4))
        t = rng.uniform(.03,.75,4)
        x = labels*t
        mean = x@p
        V = ((x-mean[:,None])**2)@p/2
        kl = np.log(np.exp(x)@p) - mean
        blocks = [[0],[1],[2],[3]] if i%2 == 0 else [[0,3],[1],[2]]
        fixed, adaptive = query_game(labels,V,blocks,2)
        assert abs(fixed-adaptive) < 4e-14
        fixed, adaptive = query_game(labels,kl,blocks,2)
        span = sum(sorted(t)[-2:])
        assert -4e-14 <= fixed-adaptive <= span**3/(9*np.sqrt(3)) + 4e-14
        for read_which in combinations(range(len(blocks)),2):
            read = np.isin(np.arange(4), sum((blocks[j] for j in read_which),[]))
            unknown = ~read
            A = sum(p[unknown]*(1-p[unknown])*t[unknown]**2)
            cross = 2*(p[read]@t[read])*(p[unknown]@t[unknown])
            end = completion(p, t, read, t.copy(), quadratic=True)
            H = end[1]-end[0]
            assert max(A/2,cross)-3e-14 <= H <= A+cross+3e-14
            assert A+cross <= 3*H+3e-14
            widths = [np.ptp(completion(p,t,read,sign*t,quadratic=True)) for sign in (-1,1)]
            np.testing.assert_allclose(widths, [H,H], atol=2e-14)
            zero = np.ptp(completion(p,t,read,np.zeros_like(t)))
            r = sum(sorted(t*unknown)[-2:])
            lower = .5 if r==0 else (np.expm1(-r)+r)/r**2
            upper = .5 if r==0 else (np.expm1(r)-r)/r**2
            assert lower*A-4e-14 <= zero <= 2*upper*A+4e-14


def test_query_selection_and_local_sensitivity():
    rng = np.random.default_rng(9461)
    for size in range(2,11):
        p = rng.dirichlet(np.ones(size))
        t = rng.uniform(0,.8,size)
        A, mass = p*(1-p)*t*t, p*t
        M = mass.sum()
        k = size//2
        def proxy(indices):
            idx = np.array(indices)
            residual = mass[idx].sum()
            return A[idx].sum()+2*residual*(M-residual)
        brute = min(proxy(s) for s in combinations(range(size),k))
        intercept = A+2*M*mass
        breaks = [0.,M]
        for i,j in combinations(range(size),2):
            if mass[i] != mass[j]:
                b = (intercept[i]-intercept[j])/(4*(mass[i]-mass[j]))
                if 0 < b < M:
                    breaks.append(b)
        breaks = np.sort(np.asarray(breaks))
        candidates = [np.argsort(intercept-4*b*mass)[:k]
                      for b in (breaks[:-1]+breaks[1:])/2]
        assert abs(min(proxy(s) for s in candidates)-brute) <= 1e-14
        grid = np.linspace(0,M,8)
        coarse = min(proxy(np.argsort(intercept-4*b*mass)[:k]) for b in grid)
        assert coarse <= brute+(grid[1]-grid[0])**2/2+1e-14
    p = np.array([.5,.5])
    read = np.array([True,False])
    for h in (.01,.001,.0001):
        t = np.array([.8,h])
        actual = np.ptp(completion(p,t,read,t.copy()))
        quiet = np.ptp(completion(p,t,read,np.zeros(2)))
        assert abs(actual/h - np.tanh(.4)) <= h*h/5
        assert abs(quiet/(h*h) - .125) <= 1e-5


if __name__ == "__main__":
    test_completion_and_worst_readings()
    test_query_game()
    test_query_selection_and_local_sensitivity()
    print("Partial readback intervals, minimax query games, fixed designs and local sensitivity passed.")
