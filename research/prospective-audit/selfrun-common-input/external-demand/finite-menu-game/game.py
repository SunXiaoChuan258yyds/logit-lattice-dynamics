"""Build the non-self decision game and check primal and dual certificates with integers."""
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from fractions import Fraction
import json

HERE = Path(__file__).resolve().parent
INPUT = HERE.parent / "reachable-heads-dec" / "finite.json"
SCALE = 10**12


def members(mask):
    return [i for i in range(7) if (mask >> i) & 1]


@lru_cache(None)
def partitions(mask, groups):
    if groups == 0:
        return [()] if mask == 0 else []
    if mask.bit_count() < groups:
        return []
    first = mask & -mask
    rest = mask ^ first
    sub = rest
    out = []
    while True:
        cell = first | sub
        for tail in partitions(mask ^ cell, groups - 1):
            out.append((cell,) + tail)
        if sub == 0:
            return out
        sub = (sub - 1) & rest


class Game:
    def __init__(self, scores, teachers=127, candidates=127):
        self.teachers = teachers
        self.candidates = candidates
        self.menus = [m for m in range(1, 128) if m & candidates == m and m.bit_count() >= 2 and teachers & ~m]
        self.inputs = [(t,m) for m in self.menus for t in members(teachers & ~m)]
        self.regret = {}
        for t,m in self.inputs:
            best = min(scores[t][a] for a in members(m))
            for a in members(m):
                self.regret[t,m,a] = scores[t][a] - best

    @lru_cache(None)
    def actions(self, cell, menu):
        ts = members(cell & ~menu)
        if not ts:
            return ()
        regret = self.regret
        available = members(menu)
        def dominates(b, a):
            rb = tuple(regret[t,menu,b] for t in ts)
            ra = tuple(regret[t,menu,a] for t in ts)
            return all(x <= y for x,y in zip(rb,ra)) and (rb != ra or b < a)
        return tuple(a for a in available if not any(dominates(b,a) for b in available))


def read_game():
    obj = json.loads(INPUT.read_bytes())
    return Game(obj["score_integer_numerators"]), obj["score_units_per_nat"]


def bounds(game, denominator, code):
    k = code["messages"]
    parts = partitions(game.teachers,k)
    q = {tuple(p): w for p,w in code["partitions"]}
    assert len(q) == len(code["partitions"]) and all(p in parts for p in q)
    assert all(type(w) is int and w > 0 for w in q.values()) and sum(q.values()) == SCALE
    mass = {c:sum(w for p,w in q.items() if c in p) for c in set().union(*q)}
    conditional = {(c,m):dict(a) for c,m,a in code["conditional"]}
    pi = {(t,m):w for t,m,w in code["adversary"]}
    assert set(pi) <= set(game.inputs) and all(type(v) is int and v>0 for v in pi.values()) and sum(pi.values()) == SCALE
    worst = {i:0 for i in game.inputs}
    for cell,w in mass.items():
        for m in game.menus:
            actions = game.actions(cell,m)
            if not actions:
                continue
            prob = conditional.pop((cell,m),{actions[0]:SCALE})
            assert set(prob) <= set(actions) and sum(prob.values()) == SCALE
            assert all(type(x) is int and x > 0 for x in prob.values())
            for t in members(cell & ~m):
                worst[t,m] += w * sum(f * game.regret[t,m,a] for a,f in prob.items())
    assert not conditional
    bayes = {}
    for cell in set().union(*parts):
        total = 0
        for m in game.menus:
            ts = [t for t in members(cell & ~m) if (t,m) in pi]
            if ts:
                total += min(sum(pi[t,m]*game.regret[t,m,a] for t in ts) for a in members(m))
        bayes[cell] = total
    low = Fraction(min(sum(bayes[c] for c in p) for p in parts),denominator*SCALE)
    high = Fraction(max(worst.values()),denominator*SCALE**2)
    assert 0 <= low <= high
    return low, high


def verify():
    record = json.loads((HERE/"certificate.json").read_bytes())
    assert record["input_sha256"] == sha256(INPUT.read_bytes()).hexdigest()
    game, denominator = read_game()
    assert len(game.inputs)==399
    for code in record["bounds"]:
        low, high = bounds(game,denominator,code)
        assert str(low) == code["lower"] and str(high) == code["upper"]
        assert high-low < Fraction(1,10**9)
        print(code["messages"],f"{float(low):.12f}",f"{float(high):.12f}")


if __name__=="__main__":
    verify()
