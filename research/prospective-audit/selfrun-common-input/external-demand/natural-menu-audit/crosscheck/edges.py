"""Directed-edge threshold sweep; integer, rational, and floating-point tables work."""
from itertools import combinations

N = 6
ALL = (1 << N) - 1
IDS = {s: tuple(i for i in range(N) if s & (1 << i)) for s in range(ALL + 1)}
PAIRS = tuple(s for s in IDS if len(IDS[s]) == 2)
TRIPLES = tuple(s for s in IDS if len(IDS[s]) == 3)
MENUS = tuple(s for s in IDS if 2 <= len(IDS[s]) <= N)


class EdgeAudit:
    def __init__(self, table):
        self.table = table
        self.ordered = {}
        for tset, ts in IDS.items():
            if not ts:
                continue
            edges = []
            for a in range(N):
                for b in range(N):
                    if a == b:
                        continue
                    gap, witness = max(((table[t][a]-table[t][b],t) for t in ts), key=lambda p:p[0])
                    if gap > 0:
                        edges.append((gap,a,b,witness))
            self.ordered[tset] = sorted(edges,key=lambda e:-e[0])
        self.cache = {}

    def threshold(self,cell,menu):
        ts = cell & ~menu
        if not ts:
            return 0
        key = (ts,menu)
        if key in self.cache:
            return self.cache[key]
        lost = 0
        for gap,a,b,_ in self.ordered[ts]:
            if menu & (1 << a) and menu & (1 << b):
                lost |= 1 << a
                if lost == menu:
                    self.cache[key] = gap
                    return gap
        self.cache[key] = 0
        return 0

    def edges_at(self,cell,menu,gamma):
        ts = cell & ~menu
        out = {}
        for gap,a,b,t in self.ordered.get(ts,[]):
            if gap <= gamma:
                break
            if a in IDS[menu] and b in IDS[menu] and a not in out:
                out[a] = (b,t,gap)
        sinks = [a for a in IDS[menu] if a not in out]
        cycle = []
        if not sinks:
            paths = []
            for a in IDS[menu]:
                path = []
                while a not in path:
                    path.append(a)
                    a = out[a][0]
                paths.append(path[path.index(a):])
            cycle = min(paths,key=lambda x:(len(x),tuple(x)))
        return sinks, out, cycle

    def maxima(self,cell):
        values = {m:self.threshold(cell,m) for m in MENUS}
        pair = max(values[m] for m in PAIRS)
        upto_three = max([pair]+[values[m] for m in TRIPLES])
        full = max(values.values())
        assert full == upto_three
        return pair, full, values


def own_pairs(menu):
    return [(1<<a) | (1<<b) for a,b in combinations(IDS[menu],2)]
