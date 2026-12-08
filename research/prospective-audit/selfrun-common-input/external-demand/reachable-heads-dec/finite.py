"""Exactly solve finite deterministic communication and a randomized distributional lower bound."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import gzip
import io
import numpy as np
from inputs import HERE, NAMES, read, save

N = len(NAMES)
ALL = (1 << N) - 1
MASKS = list(range(1, ALL + 1))


@lru_cache(None)
def members(mask):
    return tuple(i for i in range(N) if mask >> i & 1)


def named(mask):
    return [NAMES[i] for i in members(mask)]


def partitions(mask):
    if not mask:
        yield ()
        return
    first = mask & -mask
    for tail in partitions(mask ^ first):
        yield (first,) + tail
        for j in range(len(tail)):
            yield tail[:j] + (tail[j] | first,) + tail[j+1:]


def input_scores():
    raw = gzip.decompress((HERE / "native-kld.npy.gz").read_bytes())
    assert sha256(raw).hexdigest() == read(HERE / "measurement.json")["ledger_npy_sha256"]
    ledger = np.load(io.BytesIO(raw), allow_pickle=False)
    assert ledger.shape == (383, N, N) and ledger.dtype == np.dtype("<f8")
    scale = max(float(x).as_integer_ratio()[1] for x in ledger.flat)
    s = [[sum((lambda a,b: a * (scale // b))(*float(x).as_integer_ratio()) for x in ledger[:,t,a])
          for a in range(N)] for t in range(N)]
    return scale * len(ledger), s


def main():
    denom, s = input_scores()
    def value(x, unit=1):
        f = Fraction(x, denom * unit)
        return {"exact":str(f), "nat":float(f)}
    regret = {(t,m,a): s[t][a] - min(s[t][b] for b in members(m)) for t in range(N)
              for m in MASKS for a in members(m)}

    @lru_cache(None)
    def cost(cell, m, exclude_self):
        eligible = cell & ~m if exclude_self else cell
        return min(max((regret[t,m,a] for t in members(eligible)), default=0) for a in members(m))

    @lru_cache(None)
    def uniform_cost(cell, m, exclude_self):
        eligible = cell & ~m if exclude_self else cell
        return min(sum(regret[t,m,a] for t in members(eligible)) for a in members(m))

    def optimize(teachers, candidates, exclude, binaries=False):
        queries = [m for m in MASKS if m & candidates == m and len(members(m)) >= 2
                   and (not binaries or len(members(m)) == 2)]
        cells = [c for c in MASKS if c & teachers == c]
        worst = {c:max(cost(c,m,exclude) for m in queries) for c in cells}
        avg = {c:sum(uniform_cost(c,m,exclude) for m in queries) for c in cells}
        valid = sum(len(members(teachers & ~m if exclude else teachers)) for m in queries)
        assert valid > 0
        opts, random_lb = {}, {}
        count = 0
        for part in partitions(teachers):
            size = len(part)
            c = max(worst[c] for c in part)
            b = sum(avg[c] for c in part)
            if size not in opts or c < opts[size][0]:
                opts[size] = c,part
            if size not in random_lb or b < random_lb[size]:
                random_lb[size] = b
            count += 1
        table = {str(k):dict(deterministic=value(c), optimal_cells=[named(cell) for cell in part],
                             uniform_bayes_lower=value(random_lb[k], valid))
                 for k,(c,part) in sorted(opts.items())}
        needed = min(k for k,(c,_) in opts.items() if 10000*c <= denom)
        return dict(teacher_count=len(members(teachers)), candidate_count=len(members(candidates)), menus=len(queries),
                    admissible_teacher_query_pairs=valid, partitions=count, minimum_messages=needed, by_messages=table)

    nonself = optimize(ALL,ALL,True)
    binary = optimize(ALL,ALL,True,True)
    allow_self = optimize(ALL,ALL,False)
    witnesses = []
    for t,u in combinations(range(N),2):
        rows = []
        for a,b in combinations(set(range(N)) - {t,u},2):
            x,y = s[t][a]-s[t][b], s[u][a]-s[u][b]
            if x*y < 0:
                rows.append((min(abs(x), abs(y)), a,b,x,y))
        best = max(rows) if rows else None
        witnesses.append(dict(teachers=[NAMES[t],NAMES[u]], eligible_binary_menus=10,
            opposite_strict=len(rows), opposite_material=sum(r[0]*10000>denom for r in rows),
            best=None if best is None else dict(menu=[NAMES[best[1]],NAMES[best[2]]],
                signed_first_minus_second=[value(best[3]),value(best[4])], smaller_gap=value(best[0]))))
    splits = []
    for t in MASKS:
        k = len(members(t))
        if 2 <= k <= N-2:
            item = optimize(t,ALL^t,False)
            m = item["minimum_messages"]
            splits.append(dict(teachers=named(t), candidates=named(ALL^t), minimum_messages=m,
                               previous_budget_excess=item["by_messages"][str(m-1)]["deterministic"] if m>1 else None))
    out = dict(score_units_per_nat=denom, score_integer_numerators=s, names=list(NAMES), gamma="1/10000",
               all_nonself=nonself, binary_nonself=binary, including_self=allow_self, witnesses=witnesses,
               disjoint_splits=splits, split_message_frequencies=dict(Counter(x["minimum_messages"] for x in splits)))
    save(HERE / "finite.json", out)
    print("nonself, binary, including self:", *(r["minimum_messages"] for r in (nonself,binary,allow_self)))
    print("disjoint split message counts:", out["split_message_frequencies"])
    for k,z in nonself["by_messages"].items():
        print(k,z["deterministic"]["nat"],z["uniform_bayes_lower"]["nat"])


if __name__ == "__main__":
    main()
