"""Replay the reported endpoints using scalar Decimal full KL and separate enumeration."""
import argparse
from decimal import Decimal, getcontext
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
import numpy as np

from fetch import ROOT, roster

D = Decimal
getcontext().prec = 50
ZERO = D(0)
N = 8
SIZES = list(roster())
CELLS = {"all": range(8), "under_1b": range(3), "at_least_1b": range(3, 8)}


@lru_cache(maxsize=65536)
def convert(x):
    d = D.from_float(x)
    return d, d.exp()


def full_kl(scores):
    logs, probas = [], []
    for row in scores:
        values = [convert(float(x)) for x in row]
        z = sum(x[1] for x in values)
        logz = z.ln()
        probas.append([x[1]/z for x in values])
        logs.append([x[0]-logz for x in values])
    return [[sum(p * (log_t-log_q) for p, log_t, log_q in zip(probas[t], logs[t], logs[a])) for a in range(N)] for t in range(N)]


def members(mask):
    return tuple(i for i in range(N) if mask & (1 << i))


def detail(matrix, menu, cell):
    teachers = [i for i in cell if i not in menu]
    worst = []
    for a in menu:
        regret = [(matrix[t][a]-min(matrix[t][b] for b in menu), t) for t in teachers]
        size, t = max(regret, key=lambda v: v[0])
        best = min(menu, key=lambda b: matrix[t][b])
        worst.append({"choice": SIZES[a], "teacher": SIZES[t], "teacher_best": SIZES[best], "regret": str(size)})
    return min(D(x["regret"]) for x in worst), worst


def ends(matrix, mask, cell):
    actions = members(mask)
    full, proof = detail(matrix, actions, cell)
    parts = {}
    for pair in combinations(actions, 2):
        value, row = detail(matrix, pair, cell)
        parts["/".join(SIZES[a] for a in pair)] = {"risk": str(value), "actions": row}
    return max(D(r["risk"]) for r in parts.values()), full, {"full": proof, "pairs": parts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-ledger", action="store_true", help="Check menu computations from the derived directed-KL table without downloading original Parquet files.")
    parser.add_argument("--raw-root", type=Path, default=ROOT/"raw", help="Directory of downloaded original Parquet files.")
    args = parser.parse_args()
    with np.load(ROOT / "losses.npz", allow_pickle=False) as bundle:
        pack = {key: bundle[key] for key in bundle.files}
    result = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    labels = [(str(s), int(i)) for s, i in zip(pack["subject"], pack["row"])]
    known = {}
    for level, cells in result["levels"].items():
        for key, item in cells.items():
            for criterion in ("first_fixed", "widest"):
                ex = item[criterion]
                if ex is not None:
                    known[level, key, criterion] = ex
    samples = {tuple(ex["unit"]) for (level, _, _), ex in known.items() if level == "question"}
    samples.update([labels[0], labels[len(labels)//2], labels[-1]])
    totals = {}
    computed = {}
    aligned = {pair: i for i, pair in enumerate(labels)}
    for subject in sorted(set(pack["subject"])):
        if args.from_ledger:
            subject_indices = np.flatnonzero(pack["subject"] == subject)
            records = [(int(pack["row"][j]), None) for j in subject_indices]
        else:
            import pyarrow.parquet as pq
            original = [pq.read_table(args.raw_root / size / f"{subject}.parquet", columns=["predictions"])["predictions"].to_pylist() for size in SIZES]
            records = [(i, [rows[i] for rows in original]) for i in range(len(original[0])) if (str(subject), i) in aligned]
        total = [[ZERO] * N for _ in range(N)]
        count = 0
        for i, scores in records:
            key = (str(subject), i)
            saved = pack["loss"][aligned[key]]
            if scores is None:
                mat = [[D.from_float(float(v)) for v in row] for row in saved]
            else:
                mat = full_kl(scores)
                assert np.max(np.abs(np.array(mat,dtype="float64")-saved)) < 1e-12, key
            count += 1
            for t in range(N):
                total[t] = [x+y for x,y in zip(total[t], mat[t])]
            if key in samples:
                computed[key] = mat
        totals[subject] = (count, total)
        computed[(str(subject),-1)] = [[x/count for x in r] for r in total]
    n = sum(num for num, _ in totals.values())
    full = [[sum(table[t][a] for _, table in totals.values())/n for a in range(N)] for t in range(N)]
    computed["all", -1] = full
    max_error = ZERO
    checked = 0
    def check(old, new):
        nonlocal max_error, checked
        err = abs(D.from_float(float(old))-new)
        assert err < D("1e-12"), (old,new)
        max_error = max(err, max_error)
        checked += 1
    for cell, item in result["levels"]["test"].items():
        for mask, saved in item["endpoints"].items():
            p, f, _ = ends(full, int(mask), CELLS[cell])
            check(saved[0], p)
            check(saved[1], f)
    cert = {}
    for (level, cell, criterion), ex in known.items():
        matrix = computed[tuple(ex["unit"])]
        p, f, witness = ends(matrix, ex["mask"], CELLS[cell])
        check(ex["pair"], p)
        check(ex["full"], f)
        cert[f"{level}/{cell}/{criterion}"] = {"unit": ex["unit"], "menu": [SIZES[i] for i in members(ex["mask"])], "pair": str(p), "full": str(f), **witness}
    # Fixed independent spot checks against every directly enumerated legal action.
    from analyze import risk
    for k in (0, len(labels)//2, len(labels)-1):
        check_data = computed[labels[k]]
        alt = pack["loss"][k:k+1]
        for cell in CELLS.values():
            for mask in range(1, 255):
                menu = members(mask)
                ts = [t for t in cell if t not in menu]
                if ts and len(menu) >= 2:
                    check(risk(alt, ts, menu)[0], detail(check_data, menu, cell)[0])
    output = {"decimal_digits": getcontext().prec, "questions": n, "endpoints_checked": checked, "max_absolute_discrepancy": str(max_error), "examples": cert}
    target = ROOT / ("derived-verified.json" if args.from_ledger else "verified.json")
    target.write_text(json.dumps(output, indent=2)+"\n", encoding="utf-8")
    print(n, checked, max_error)


if __name__ == "__main__":
    main()
