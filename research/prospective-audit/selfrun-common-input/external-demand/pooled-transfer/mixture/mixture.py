"""Compute exact one-file minimax certificates and the TV radius of a pooled switch."""
from fractions import Fraction as Q
from itertools import combinations
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
FIRST = HERE.parents[1] / "block-holdout"
MARGIN = Q(1, 10000)


def read(path):
    return json.loads(path.read_bytes())


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def solve(matrix, rhs):
    """A unique solution in rationals, or None for a singular square system."""
    rows = [[Q(x) for x in r] + [Q(y)] for r, y in zip(matrix, rhs)]
    n = len(rhs)
    for col in range(n):
        piv = next((i for i in range(col, n) if rows[i][col]), None)
        if piv is None:
            return None
        rows[col], rows[piv] = rows[piv], rows[col]
        rows[col] = [x / rows[col][col] for x in rows[col]]
        for i, row in enumerate(rows):
            if i != col and row[col]:
                rows[i] = [x-row[col]*z for x, z in zip(row, rows[col])]
    return tuple(row[-1] for row in rows)


def minimax(excess):
    n = len(excess)
    m = len(excess[0])
    # Variables are m probabilities and the largest expected excess v.
    faces = [[int(i==j) for j in range(m)] + [0] for i in range(m)]
    faces += [list(row) + [-1] for row in excess]
    best = None
    for active in combinations(faces, m):
        point = solve([[1]*m + [0], *active], [1] + [0]*m)
        if point is None:
            continue
        q, v = point[:-1], point[-1]
        if min(q) >= 0 and all(dot(row,q)<=v for row in excess):
            if best is None or (v,q) < best:
                best = v,q
    if best is None:
        raise ArithmeticError("No primal vertex")
    v,q = best
    tight = [i for i, row in enumerate(excess) if dot(row,q)==v]
    for k in range(1, min(m,len(tight))+1):
        for ids in combinations(tight,k):
            for cols in combinations(range(m), k-1):
                weights = solve([[1]*k, *[[excess[i][j] for i in ids] for j in cols]],
                                [1]+[v]*(k-1))
                if weights is None or min(weights)<=0:
                    continue
                if all(sum(weights[a]*excess[i][j] for a,i in enumerate(ids))>=v for j in range(m)):
                    return q, v, dict(zip(ids,weights))
    raise ArithmeticError("No matching dual certificate")


def radius(values, threshold):
    """Smallest TV distance from uniform to any mixture with mean <= threshold."""
    n = len(values)
    base = sum(values)/n
    if base <= threshold:
        return Q(0), []
    bottom = min(range(n), key=values.__getitem__)
    if values[bottom] > threshold:
        return None, []
    need = base - threshold
    moves = []
    for i in sorted(range(n), key=values.__getitem__, reverse=True):
        drop = values[i]-values[bottom]
        if not drop or not need:
            break
        mass = min(Q(1,n),need/drop)
        moves.append((i, bottom, mass))
        need -= mass*drop
    assert need == 0
    return sum(z for _,_,z in moves), moves


def summarize():
    native = read(FIRST/"results.json")["blocks"]
    cache = read(FIRST/"predictions.json")["blocks"]
    records = []
    for j in range(4):
        menus = [b["menus"][j] for b in native]
        ids = [b["chunk"] for b in native]
        files = cache[str(ids[0])][str(j)].get("menu") or list(menus[0]["truth"])
        assert all(set(files)==set(row["truth"]) for row in menus)
        ex = [[Q(r["truth"][a])-min(map(Q,r["truth"].values())) for a in files] for r in menus]
        q,worst,prior = minimax(ex)
        mean = [sum(row[k] for row in ex)/len(ex) for k in range(len(files))]
        records.append(dict(files=files, probabilities=[str(x) for x in q], worst=str(worst),
                            dual={str(ids[k]):str(z) for k,z in prior.items()},
                            uniform_best_file=files[min(range(len(files)),key=mean.__getitem__)],
                            uniform_best_file_minus_block_oracle=str(min(mean)),
                            uniform_lottery_minus_block_oracle=str(dot(q,mean)),
                            fixed_worst=[str(max(x[k] for x in ex)) for k in range(len(files))]))
    diff = [Q(b["menus"][3]["truth"]["oct-bartowski"])-Q(b["menus"][3]["truth"]["unsloth"]) for b in native]
    pair = "oct-bartowski/unsloth"
    series = {k:[Q(cache[str(b["chunk"])]["3"]["pairs"][pair][k]) for b in native] for k in ("point","lo","hi")}
    sens = {}
    for k,d in {"native":diff,**series}.items():
        sens[k] = {}
        for cutoff in (Q(0), MARGIN):
            r,moves = radius(d,cutoff)
            sens[k][str(cutoff)] = dict(radius=None if r is None else str(r),
                transfers=[[ids[i],ids[j],str(amt)] for i,j,amt in moves])
    return dict(design="49230c1",scope="first 16 blocks only",menus=records,
                oct_bartowski_minus_unsloth=sens,drop_one_TV="1/16")


if __name__=="__main__":
    result = summarize()
    path = HERE/"frozen.json"
    blob = (json.dumps(result,indent=2)+"\n").encode()
    if path.exists():
        assert path.read_bytes()==blob
    else:
        path.write_bytes(blob)
    for x in result["menus"]:
        print(x["files"], list(map(lambda s:round(float(Q(s)),8),x["probabilities"])), float(Q(x["worst"])))
    print("TV", {k:{t:float(Q(v["radius"])) for t,v in a.items()}
                 for k,a in result["oct_bartowski_minus_unsloth"].items()})
