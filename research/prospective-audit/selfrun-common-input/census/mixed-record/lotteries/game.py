"""Exact three-action minimax over archived binary64 payoffs, using Python integers."""
from fractions import Fraction as F
from itertools import combinations
from math import gcd, lcm


def minimax3(rows):
    """Three actions and any positive finite number of adversarial columns."""
    if len(rows) != 3 or not rows[0] or any(len(x) != len(rows[0]) for x in rows):
        raise ValueError("Three equally long nonempty payoff rows required")
    q = [[F(x) for x in row] for row in rows]
    scale = lcm(*(v.denominator for row in q for v in row))
    cols = list(zip(*[[int(v*scale) for v in row] for row in q]))
    candidates = [(1,0,0), (0,1,0), (0,0,1)]
    for left, right in combinations(cols, 2):
        delta = [a-b for a,b in zip(left,right)]
        for i,j in combinations(range(3),2):
            if delta[i]*delta[j] < 0:
                x = [0,0,0]
                x[i],x[j] = abs(delta[j]),abs(delta[i])
                candidates.append(tuple(x))
    for a,b,c in combinations(cols,3):
        u = [x-y for x,y in zip(a,b)]
        v = [x-y for x,y in zip(a,c)]
        x = tuple(u[(i+1)%3]*v[(i+2)%3]-u[(i+2)%3]*v[(i+1)%3] for i in range(3))
        if min(x) < 0:
            x = tuple(-y for y in x)
        if min(x) >= 0 and max(x) > 0:
            candidates.append(x)
    best, denom, chosen = None, None, None
    for x in candidates:
        mass = sum(x)
        risk = max(sum(p*z for p,z in zip(x,col)) for col in cols)
        if best is None or risk*denom < best*mass:
            best,denom,chosen = risk,mass,x
    pi = tuple(F(v,denom) for v in chosen)
    value = F(best,denom*scale)
    assert min(pi)>=0 and sum(pi)==1
    assert value == max(sum(p*z for p,z in zip(pi,col)) for col in zip(*q))
    return value, pi


def certified_game(rows):
    """Return matching primal and dual feasible solutions for a finite game."""
    value, pi = minimax3(rows)
    # A dual extreme strategy needs at most three worlds. Subgames suffice.
    n = len(rows[0])
    for group in combinations(range(n),min(3,n)):
        padded = list(group)+[group[0]]*(3-len(group))
        opposite = [[-F(row[j]) for row in rows] for j in padded]
        minus, lam = minimax3(opposite)
        if minus == -value:
            prior = [F(0)]*n
            for j,v in zip(padded,lam):
                prior[j] += v
            assert min(prior)>=0 and sum(prior)==1
            assert min(sum(x*y for x,y in zip(prior,row)) for row in rows)==value
            return value, pi, prior
    raise ArithmeticError("Exact primal optimum lacks a matching dual witness")

