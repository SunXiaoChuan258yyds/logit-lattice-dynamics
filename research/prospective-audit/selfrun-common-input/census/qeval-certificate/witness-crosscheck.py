"""Join every constructed compatible world to the upper bounds for its actual packet."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
from itertools import permutations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
GAMMA = Fraction(1, 10000)
GUARDED = GAMMA + Fraction(1, 100000000)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scope_checks(family, panel, bits, directions, upper, registered):
    rows = upper["menus"]["all"]
    actions_by_menu = {tuple(sorted(row[bits]["regret"])): row[bits] for row in rows}
    require(len(actions_by_menu) == len(rows) == registered["denominator"], "Menu keys differ")
    pairs = {pair for menu in actions_by_menu for pair in permutations(menu, 2)}
    require(set(directions) == pairs, "Incomplete or extraneous direction")
    box = upper["bounds"]["all"][bits]
    row_codes = Counter(c for record in directions.values() for c in record["recipe"])
    call_count = sum(record["writer_calls"] for record in directions.values())
    fired = sum(row_codes[c] for c in "012")
    attempted = 3 * row_codes["."] + sum((i + 1) * row_codes[str(i)] for i in range(3))
    # Each trial that reaches the writer either mismatches or ends the row search.
    require(call_count == registered["alternative_writer_calls"] and fired == registered["accepted_rows"]
            and fired <= call_count <= attempted, "Writer counts differ")
    for (a, b), record in directions.items():
        key = "/".join(sorted((a, b)))
        for mode in ("offset", "avx2"):
            left, right = box[mode][key]
            if a > b:
                left, right = -right, -left
            for source in ("original_gap", "witness_gap"):
                lo, hi = record[source]
                require(left <= lo <= hi <= right,
                        f"{family}/{panel}/SCQ{bits}/{a}/{b}/{mode}: {source} outside envelope")

    counts = Counter()
    cross = {mode: Counter() for mode in ("offset", "avx2")}
    special = {}
    primary = {tuple(sorted(key.split("/"))) for key in registered["primary_menus"]}
    for menu, scores in actions_by_menu.items():
        g = {a: Fraction(0) for a in menu}
        for a, b in permutations(menu, 2):
            for field in ("original_gap", "witness_gap"):
                lo, hi = map(Fraction, directions[a, b][field])
                g[a] = max(g[a], lo)
                g[b] = max(g[b], -hi)
        det = min(g.values())
        rand = 1 / sum(1 / x for x in g.values()) if det else Fraction(0)
        num = sum(x > GUARDED for x in g.values())
        counts["menus"] += 1
        counts["excluded_actions"] += num
        counts["deterministic_impossible"] += det > GUARDED
        counts["randomized_impossible"] += rand > GUARDED
        counts["deterministic_lower_zero"] += not det
        counts["deterministic_positive_at_most_guarded"] += 0 < det <= GUARDED
        choice = scores["native"]["matched_qeval"]
        missed = Fraction(scores["regret"][choice]) > GUARDED
        counts["qeval_point_misses"] += missed
        counts["missed_and_deterministic_impossible"] += missed and det > GUARDED
        counts["missed_and_randomized_impossible"] += missed and rand > GUARDED

        info = {}
        for mode, table in cross.items():
            eligible = set()
            action_upper = {}
            for a in menu:
                upper_gaps = [0.]
                for b in menu:
                    if b != a:
                        interval = box[mode]["/".join(sorted((a, b)))]
                        upper_gaps.append(interval[1] if a < b else -interval[0])
                action_upper[a] = max(upper_gaps)
                require(g[a] <= Fraction(action_upper[a]), "Action lower exceeds upper")
                if Fraction(action_upper[a]) <= GAMMA:
                    eligible.add(a)
            require(eligible == set(scores["eligible"][mode]), "Stored release differs")
            table["certified_menu"] += bool(eligible)
            table["certified_actions"] += len(eligible)
            table["abstained"] += not eligible
            table["abstained_and_deterministic_impossible"] += not eligible and det > GUARDED
            table["abstained_and_randomized_impossible"] += not eligible and rand > GUARDED
            table["abstained_without_deterministic_witness"] += not eligible and det <= GUARDED
            info[mode] = dict(eligible=sorted(eligible), deterministic_upper=min(action_upper.values()))
        if det > GUARDED or menu in primary:
            special["/".join(menu)] = dict(action_lower={a:float(x) for a,x in g.items()},
                deterministic_lower=float(det), randomized_lower=round_down(rand),
                qeval_point_action=choice, qeval_point_regret=scores["regret"][choice],
                physical_upper=info)
    for here, there in (("menus", "menus_checked"), ("deterministic_impossible", "all_deterministic"),
                        ("randomized_impossible", "all_randomized"), ("excluded_actions", "excluded_actions")):
        require(counts[here] == registered[there], f"Independent count mismatch: {here}")
    return dict(counts=counts, upper_readers=cross, original_rows=24,
                alternative_writer_calls=call_count, byte_mismatches=call_count-fired,
                proposed_without_score_increase=attempted-call_count,
                accepted_shift_counts={str(s):row_codes[str(i)] for i,s in enumerate((0,1,16))},
                fallback_rows=row_codes["."], primary_and_positive_menus=special)


def round_down(x):
    import math
    y = float(x)
    return math.nextafter(y, -math.inf) if Fraction(y) > x else y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=HERE/"witness-summary.json")
    parser.add_argument("--upper", type=Path, default=HERE/"upper-bounds")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    results = {}
    report = read(args.report)
    for family, registered in report["families"].items():
        path = HERE / f"witness-{family}.json"
        require(digest(path) == registered["artifact_sha256"], "Witness archive differs")
        archive = read(path)
        require(archive["header"]["builder_sha256"] == digest(HERE/"witness-build.py"), "Builder differs")
        for panel in ("designed", "panel1", "panel2"):
            filename = f"{'census' if panel=='designed' else panel}-{family}.json"
            upperpath = args.upper / filename
            upper = read(upperpath)
            require(upper["family"] == family and upper["panel"] == filename.split("-")[0]
                    and upper["protocol"] == report["protocol_commit"], "Physical-bound source mismatch")
            for bits in ("4", "8"):
                prefix = f"{panel}/{bits}/"
                directions = {tuple(k[len(prefix):].split("/")): v for k,v in archive["directions"].items()
                              if k.startswith(prefix)}
                record = scope_checks(family, panel, bits, directions, upper, registered["tests"][f"{panel}/{bits}"])
                record["upper_archive_sha256"] = digest(upperpath)
                results[f"{family}/{panel}/{bits}"] = record
                print(family, panel, bits, record["counts"])
    contents = (json.dumps(results, indent=2, allow_nan=False) + "\n").encode()
    if args.out:
        if args.out.exists():
            require(args.out.read_bytes() == contents, "Existing cross-check differs")
        else:
            with args.out.open("xb") as f:
                f.write(contents)


if __name__ == "__main__":
    main()

