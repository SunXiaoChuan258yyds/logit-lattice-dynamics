"""Exact possible pair-pass/menu-fail thresholds under closed independent decimal rounding cells."""
from itertools import combinations, permutations


def one_coordinate(a,b,c):
    """Require a-b>g, c-b<=g and a-c<=g for values chosen in their cells."""
    _, la, ua = a
    _, lb, ub = b
    _, lc, uc = c
    if lc >= ua or lb >= uc:
        return None
    # Doubled integer units keep a possible half-unit lower endpoint exact.
    lo = max(0,2*(lc-ub),la-ub,2*(la-uc))
    hi = 2*(ua-lb)
    return (lo,hi) if lo<hi else None


def triple_windows(cells, indices):
    windows=[]
    for a,b,c in (indices,(indices[0],indices[2],indices[1])):
        for dims in permutations(range(3)):
            edges=zip(((a,b,c),(b,c,a),(c,a,b)),dims)
            intervals=[one_coordinate(cells[i][d],cells[j][d],cells[k][d]) for (i,j,k),d in edges]
            if all(intervals):
                lo=max(x[0] for x in intervals)
                hi=min(x[1] for x in intervals)
                if lo<hi:
                    windows.append((lo,hi))
    return windows


def all_triangles(cells, members):
    return {sum(1<<i for i in ids):windows for ids in combinations(members,3)
            if (windows:=triple_windows(cells,ids))}


def strict_orders(cells, members):
    count=0
    for ids in combinations(members,3):
        for a,b,c in (ids,(ids[0],ids[2],ids[1])):
            for dims in permutations(range(3)):
                for (i,j,k),d in zip(((a,b,c),(b,c,a),(c,a,b)),dims):
                    A,B,C=cells[i][d],cells[j][d],cells[k][d]
                    # Some a>c>b exists iff c's closed cell meets (lower_b,upper_a).
                    if not (B[1]<A[2] and B[1]<C[2] and C[1]<A[2]):
                        break
                else:
                    count+=1
    return count
