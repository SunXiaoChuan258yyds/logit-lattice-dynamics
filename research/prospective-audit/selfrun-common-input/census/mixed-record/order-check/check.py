"""Independent finite checks of the realized-record order. No project imports or input files."""
from fractions import Fraction as F
from itertools import combinations, product
from math import exp, isclose, log


def mixed_two_states(regrets):
    """An optimal point on the lower boundary of a convex polygon has <=2 sources."""
    values = [max(row) for row in regrets]
    for (x, y), (u, v) in combinations(regrets, 2):
        den = (x-y) - (u-v)
        if den:
            a = (v-u)/den
            if 0 <= a <= 1:
                values.append(a*x + (1-a)*u)
    return min(values)


def endpoint_game(lines, width):
    left, right = zip(*[(a, a+width*b) for a, b in lines])
    regrets = [(x-min(left), y-min(right)) for x, y in zip(left, right)]
    return min(max(row) for row in regrets), mixed_two_states(regrets)


def test_arbitrary_menus():
    # Affine losses include unnormalized ones, thus testing a larger class.
    lines = list(product((F(0), F(1,8), F(1,2)), (F(-1,2), F(0), F(1,4), F(1,2))))
    count = 0
    for width in (F(1,8), F(1,2), F(7,8)):
        for n in range(2, 6):
            for menu in combinations(lines, n):
                pure, mixed = endpoint_game(menu, width)
                B = max(b for _,b in menu)-min(b for _,b in menu)
                assert pure <= B*width/2 and mixed <= B*width/4
                count += 1
        assert endpoint_game(((F(0), F(1)), (width/2, F(0))), width) == (width/2, width/4)
    return count


def test_records():
    # In 2 rows of 2 tokens, these lines have identical projections but different joint cells.
    # Teachers are identified by the first-token probabilities in the two rows.
    both = (F(1,2), F(1,2))
    P = ((0,0), both, (1,1))
    Q = ((0,1), both, (1,0))
    assert all({p[i] for p in P} == {q[i] for q in Q} for i in (0,1))
    # Nearest anti-diagonal point to (t,t) is (1/2,1/2), by the triangle inequality.
    delta = max(abs(x[0]-F(1,2)) for x in P)
    assert delta == F(1,2)
    t = F(3,4)
    def values(xs):
        gaps = [F(sum(w),2)-t for w in xs]
        u, l = max(F(0),max(gaps)), max(F(0),-min(gaps))
        return min(u,l), u*l/(u+l) if u+l else F(0)
    assert values(Q) == (0,0) and values(P) == (F(1,4),F(3,16))
    # A pair of disjoint singleton cells always gives v_P=v_Q=0 despite positive excess.
    assert values((P[0],)) == values((P[-1],)) == (0,0)
    # Adding a convex combination changes a raw fiber but not its worst regret.
    assert values(P) == values((P[0],P[-1]))
    for n in (3,10,100,1000):
        delta = F(1,n)
        # Q=[0,1-delta], P=[0,1], and g(p)=p-1+delta.
        assert mixed_two_states([(F(0),delta),(1-delta,F(0))]) == delta*(1-delta)


def test_multifile_gap():
    # The loss columns cycle the same multiset, so subtracting log-softmax adds one common constant.
    n = 3
    losses = [[F((j+i)%n,n) for i in range(n)] for j in range(n)]
    normalizers = [sum(exp(-float(x)) for x in row) for row in losses]
    assert all(isclose(z,normalizers[0]) for z in normalizers)
    for a,b in combinations(losses,2):
        sep = [x-y for x,y in zip(a,b)]
        assert max(sep)-min(sep) == 1
    assert min(max(row) for row in losses) == F(2,3) > F(1,2)
    # Uniform mixes give the upper bound for the reader and the lower bound for the adversary.
    assert all(sum(row)/n == F(1,3) for row in losses)
    assert all(sum(col)/n == F(1,3) for col in zip(*losses))
    assert F(1,3) > F(1,4)


def test_positive_files():
    # A tied minimum, nonzero row constants, and one constant row.
    direction = ((-3.,-3.,-2.), (7.,7.,7.), (10.,10.25,10.5))
    fraction, B = .73, 2.5
    for row in direction:
        lo,hi = min(row),max(row)
        t = lo + fraction*(hi-lo)
        if lo == hi:
            q0 = [1/len(row)]*len(row)
        else:
            vals = [exp(B*(x-t)) for x in row]
            imin,imax = row.index(lo),row.index(hi)
            # Give every coordinate a small mass; allocate the remainder between extreme entries.
            tiny = 1e-5
            avail = 1-len(row)*tiny
            hi_weight = (1-tiny*sum(vals)-avail*vals[imin])/(vals[imax]-vals[imin])
            q0 = [tiny]*len(row)
            q0[imax] += hi_weight
            q0[imin] += avail-hi_weight
        q1 = [p*exp(B*(x-t)) for p,x in zip(q0,row)]
        assert min(q0)>0 and min(q1)>0 and isclose(sum(q0),1) and isclose(sum(q1),1)
        assert all(isclose(log(q/p), B*(x-t),abs_tol=1e-12) for p,q,x in zip(q0,q1,row))


if __name__ == "__main__":
    count = test_arbitrary_menus()
    test_records()
    test_multifile_gap()
    test_positive_files()
    print(f"{count} exact finite menus passed, plus sharpness, joint fibers, and positive-file checks.")

