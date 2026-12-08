"""Retrospective score-difference queries on two frozen, shared deployment catalogues."""
import argparse
from collections import Counter
from itertools import combinations, permutations, product
import json
import math
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import recompute as data

PROTOCOL = "d9a00b14f05b664272cd4ce60ba71867607239decf8964f70aa1b47334f0cb5a"
SCALE = 1 << 1074  # Every finite binary64 is an integer multiple of 2^-1074.
LIMIT = SCALE // 10000
COUNTS = (0, 1, 2, 3, 6)
INF = math.inf


def scaled(value):
    n, denominator = value.as_integer_ratio()
    return n * (SCALE // denominator)


def empty(n):
    return [[0 if i == j else INF for j in range(n)] for i in range(n)]


def packet_matrix(names, paired, groups):
    expected = {tuple(sorted((i, j))) for x, y in combinations(groups, 2) for i, j in product(x, y)}
    matrix = empty(len(names))
    found = set()
    for pair, (lo, hi) in paired.items():
        a, b = [names.index(name) for name in pair.split("/")]
        found.add(tuple(sorted((a,b))))
        matrix[a][b], matrix[b][a] = scaled(hi), -scaled(lo)
    data.require(found == expected, "Cross-stratum bounds incomplete")
    return matrix


def calibration_edges(matrix, measured):
    updated = [row.copy() for row in matrix]
    for a, b in permutations(measured, 2):
        updated[a][b] = min(updated[a][b], measured[a][1] - measured[b][0])
    return updated


def floyd(matrix):
    graph = [row.copy() for row in matrix]
    n = len(graph)
    for k in range(n):
        for i in range(n):
            start = graph[i][k]
            if start == INF:
                continue
            for j, finish in enumerate(graph[k]):
                if finish != INF:
                    edge = start + finish
                    if edge < graph[i][j]:
                        graph[i][j] = edge
    data.require(all(graph[i][i] == 0 for i in range(n)), "Negative cycle")
    return graph


def via_offset(base, measured):
    # base has already been closed. Ignore missing legs before adding large exact integers.
    if not measured:
        return base
    n = len(base)
    enter = [min((base[i][a] + hi for a, (_, hi) in measured.items() if base[i][a] != INF), default=INF)
             for i in range(n)]
    leave = [min((base[b][j] - lo for b, (lo, _) in measured.items() if base[b][j] != INF), default=INF)
             for j in range(n)]
    return [[min(base[i][j], enter[i] + leave[j]) if enter[i] != INF and leave[j] != INF else base[i][j]
             for j in range(n)] for i in range(n)]


def independent_closure(base, closed_base, measured):
    actual = floyd(calibration_edges(base, measured))
    data.require(actual == via_offset(closed_base, measured), "Floyd and offset updates disagree")
    return actual


def check_dense_bounds(graph, dense):
    count = 0
    for i, row in enumerate(graph):
        for j, bound in enumerate(row):
            if i == j or bound == INF:
                continue
            data.require(dense[i][1] - dense[j][0] <= bound, f"Closed bound misses dense enclosure: {i},{j}")
            count += 1
    return count


def evaluate(graph, menus, preferred, dense, points, *, masks=False):
    checked = check_dense_bounds(graph, dense)
    counts = Counter()
    allowed, issued = [], []
    for n, menu in enumerate(menus):
        upper = {i: max(graph[i][j] for j in menu) for i in menu}
        good = [i for i in menu if upper[i] <= LIMIT]
        first = preferred[n] if preferred else None
        if first is None or first not in good:
            # Roles are early, middle, late in the menu, but the original tie order is early, late, middle.
            first = min(good, key=lambda i: (upper[i], (0, 2, 1)[menu.index(i)]), default=None)
        counts["certified_menus"] += first is not None
        counts["admissible_actions"] += len(good)
        for i in good:
            regret = points[i] - min(points[j] for j in menu)
            low = max([0] + [dense[i][0] - dense[j][1] for j in menu if j != i])
            high = max([0] + [dense[i][1] - dense[j][0] for j in menu if j != i])
            status = "indeterminate"
            if abs(regret - data.GAMMA) > 1e-8:
                if high <= LIMIT:
                    status = "adequate"
                elif low > LIMIT:
                    status = "material"
            counts["actions_" + status] += 1
            if i == first:
                counts["issued_" + status] += 1
        if masks:
            allowed.append(format(sum(1 << k for k,i in enumerate(menu) if i in good), "x"))
            issued.append("0" if first is None else str(menu.index(first)+1))
    counts["abstained_menus"] = len(menus) - counts["certified_menus"]
    summary = {k:counts[k] for k in ("certified_menus", "abstained_menus", "admissible_actions",
               "actions_adequate", "actions_material", "actions_indeterminate",
               "issued_adequate", "issued_material", "issued_indeterminate")}
    summary["finite_dense_bounds_verified"] = checked
    if masks:
        summary.update(admissible_masks="".join(allowed), issued_roles="".join(issued))
    return summary


def run_family(family, rows):
    pred = data.locked(f"census/records/{family}-forecast.json", data.CENSUS)
    names = sorted(rows)
    groups = [[i for i, name in enumerate(names) if pred["candidates"][name]["stratum"] == s] for s in data.STRATA]
    menus = list(product(*groups))
    records = [pred["menus"]["/".join(names[i] for i in m)] for m in menus]
    order = [i for rank in zip(*groups) for i in rank]
    stats = data.losses(rows, data.ROWS)
    all_intervals = [(scaled(stats[k][2]), scaled(stats[k][3])) for k in names]
    points = [stats[k][0] for k in names]
    family_result = {"candidates": names, "menus": len(menus), "scheduled_prefix": [names[i] for i in order[:6]],
                     "widths": {}}
    null = empty(len(names))
    for bit in ("4", "8"):
        tier = pred["tiers"][bit]
        base = packet_matrix(names, tier["paired"], groups)
        closed = floyd(base)
        pref = [names.index(r["picks"][bit]["midpoint"]) for r in records]
        direct = evaluate(base, menus, pref, all_intervals, points, masks=True)
        for digit, menu, record in zip(direct["issued_roles"], menus, records):
            expected = record["picks"][bit]["paired"]
            data.require((None if digit == "0" else names[menu[int(digit)-1]]) == expected, "Original direct action")
        fixed = []
        for t in COUNTS:
            measured = {i:all_intervals[i] for i in order[:t]}
            alone = independent_closure(null, null, measured)
            together = independent_closure(base, closed, measured)
            fixed.append({"files": t, "candidate_rows": 24*t, "pair_intervals": t*(t-1)//2,
                          "calibration_only": evaluate(alone, menus, None, all_intervals, points, masks=True),
                          "packet_and_calibration": evaluate(together, menus, pref, all_intervals, points, masks=True)})
        data.require(all(fixed[0][k] == fixed[1][k] for k in ("calibration_only","packet_and_calibration")),
                     "Single file changed a relative bound")
        histogram = Counter()
        material = indeterminate = 0
        for i, j in combinations(range(len(names)), 2):
            measured = {i:all_intervals[i], j:all_intervals[j]}
            graph = independent_closure(base, closed, measured)
            outcome = evaluate(graph, menus, pref, all_intervals, points)
            histogram[outcome["certified_menus"]] += 1
            material += outcome["actions_material"]
            indeterminate += outcome["actions_indeterminate"]
        values = list(histogram.elements())
        family_result["widths"][bit] = {"packet_bytes": tier["native_bytes"], "direct": direct, "fixed_schedule":fixed,
            "all_two_file_choices": {"choices":len(values), "min":min(values), "median":statistics.median(values),
                                   "max":max(values), "histogram":dict(sorted(histogram.items())),
                                   "admissible_material":material, "admissible_indeterminate":indeterminate}}
    return family_result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="Save or compare a result JSON")
    args = p.parse_args()
    data.require(data.digest(HERE/"PROTOCOL.md") == PROTOCOL, "Calibration protocol differs")
    rows, _ = data.read_stats(data.STATS)
    report = {"protocol_sha256":PROTOCOL, "initial_commit":data.INITIAL, "census_commit":data.CENSUS,
              "stats_sha256":data.STATS_SHA, "families":{f:run_family(f, rows[f]) for f in data.FAMILIES}}
    raw = (json.dumps(report, indent=2, allow_nan=False)+"\n").encode()
    if args.out:
        if args.out.exists():
            data.require(args.out.read_bytes() == raw, f"Existing calibration replay differs: {args.out}")
        else:
            with args.out.open("xb") as stream:
                stream.write(raw)
    for family, result in report["families"].items():
        for bit, tier in result["widths"].items():
            fixed = tier["fixed_schedule"]
            sweep = tier["all_two_file_choices"]
            print(family, bit, "direct", tier["direct"]["certified_menus"],
                  "measured-only", [x["calibration_only"]["certified_menus"] for x in fixed],
                  "combined", [x["packet_and_calibration"]["certified_menus"] for x in fixed],
                  "all-twos", [sweep[k] for k in ("choices", "min", "median", "max")])


if __name__ == "__main__":
    main()
