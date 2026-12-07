"""Enumerate exact messages for any fixed future menu family on the historical Qwen catalogue."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import gzip
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from wire import NAMES, ORDERS, decode, encode
AUDIT = HERE.parent
LIB = AUDIT / "library-information"
GAMMA = Q(1, 10000)
MENUS = [x for r in range(1,6) for x in combinations(NAMES,r)]
SPECIAL = ("rom", "static")


def read(path, sha=None):
    data = path.read_bytes()
    if sha is not None:
        assert hashlib.sha256(data).hexdigest() == sha
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def patterns(orders, menus):
    return {tuple(min(menu, key=order.index) for menu in menus) for order in orders}


def context():
    summary = read(LIB/"physical-independent-summary.json", "ffef8f7acc8f65271f34e93a4d203195e3a9845f75b72eb89abd8c606686bf24")
    details = read(LIB/"physical-independent-writers.json.gz", summary["detailed_receipt_sha256"])
    peak = read(AUDIT/"qwen-stress/predictions/maximum-predictions.json", summary["inputs"]["locked_maximum"])
    six = read(LIB/"physical-six-upper.json", "41a393c0e4200921e09ed85e1377c9bd557ae4c77974eff975691e71f11a5e85")
    witness = read(AUDIT/"native/fullword/normalizer/evidence/prefix12-witness.json")
    assert witness["physical_paid_prefix_sha256"] == summary["inputs"]["prefixes"]["12"]
    a, b = Q(witness["source_interval"][0]), -Q(witness["witness_interval"][1])
    assert a*b > GAMMA*(a+b)
    families, public = {0: ORDERS}, {}
    for level in summary["levels"]:
        w = level["bits"]
        stage = peak["maximum_pair_bounds_by_bits"][str(w)]
        assert stage["prefix_sha256"] == summary["inputs"]["prefixes"][str(w)]
        ends = {}
        for pair, (lo,hi) in stage["physical_pair_intervals"].items():
            i,j = pair.split("/")
            ends[i,j], ends[j,i] = Q(hi), -Q(lo)
        if w == 6:
            for pair, val in six["mean_upper"].items():
                i,j = pair.split("-")
                ends[i,j] = min(ends[i,j],Q(val))
        if w == 16:
            l,u = map(Q,summary["full_word_rom_static"])
            ends["static","rom"] = min(ends["static","rom"],-l)
            ends["rom","static"] = min(ends["rom","static"],u)
        prec = {pair for pair, hi in ends.items() if hi < 0}
        assert prec == set(map(tuple,level["precedence"]))
        orders = [o for o in ORDERS if all(o.index(i)<o.index(j) for i,j in prec)]
        if w in (4,6):
            original = details["cross" + str(w)]["orders"]
            repaired = details["amended" + str(w)]["orders"]
            assert {tuple(v["order"]) for v in original if Q(v["numpy_margin_lower"])>2*GAMMA} == set(orders)
            assert {tuple(v["order"]) for v in repaired if Q(v["margin_lower"])>2*GAMMA} == set(orders)
        if w in (8,12,16):
            differing = [m for m in MENUS if len(patterns(orders,[m]))>1]
            assert differing == [SPECIAL]
            for menu in MENUS:
                if menu == SPECIAL and w != 16:
                    continue
                choice = "static" if menu == SPECIAL else min(menu,key=orders[0].index)
                assert all(ends[choice,j] <= (GAMMA if menu == SPECIAL else 0) for j in menu if j!=choice)
        # At 16 bits, on the sole ambiguous pair choose Static, whose worst excess fits gamma.
        families[w] = tuple(orders) if w != 16 else (next(o for o in orders if o.index("static")<o.index("rom")),)
        public[w] = (stage["bytes"], {i:float(ends["artemis",i]) for i in NAMES if i!="artemis"})
    return families, public


def component_count(edges):
    parts = [{v} for v in NAMES]
    for a,b in edges:
        left = next(x for x in parts if a in x)
        right = next(x for x in parts if b in x)
        if left is not right:
            parts.remove(right)
            left.update(right)
    return len(parts)


def verify_graphs():
    edges = list(combinations(NAMES, 2))
    sub_counts = [(-1)**(len(s)+len(NAMES)+component_count(s)) for mask in range(1<<len(edges))
                  for s in [[e for j,e in enumerate(edges) if mask>>j&1]]]
    distribution = Counter()
    for mask in range(1<<len(edges)):
        menus = [e for j,e in enumerate(edges) if mask>>j&1]
        count = len(patterns(ORDERS,menus))
        # Whitney's inclusion-exclusion form of the chromatic polynomial at -1.
        t, value = mask, sub_counts[0]
        while t:
            value += sub_counts[t]
            t = (t-1)&mask
        assert count == value
        distribution[count] += 1
    return {str(k):v for k,v in sorted(distribution.items())}


def example_families():
    pairs = list(combinations(NAMES,2))
    groups = {f"all_size_{r}":[m for m in MENUS if len(m)==r] for r in (2,3,4,5)}
    groups.update(all_nonempty=MENUS, all_sizes_at_least_three=[m for m in MENUS if len(m)>=3],
        artemis_against_each=[p for p in pairs if "artemis" in p],
        importance_against_each=[p for p in pairs if "importance" in p],
        contingency_shortlists=[("importance","rom","static"),("rom","static"),NAMES],
        no_queries=[])
    return groups


def result():
    families, public = context()
    table = {name:{str(w):len(patterns(orders,menus)) for w,orders in families.items()}
             for name, menus in example_families().items()}
    assert [list(table[f"all_size_{r}"].values()) for r in range(2,6)] == [
        [120,120,8,2,2,1],[60,60,4,1,1,1],[20,20,2,1,1,1],[5,5,1,1,1,1]]
    assert all(decode(encode(o))==o for o in ORDERS)
    single = {",".join(m):{str(w):len(patterns(orders,[m])) for w,orders in families.items()} for m in MENUS}
    return {"widths":[0,4,6,8,12,16], "sufficient_and_necessary_messages": table,
            "fixed_menu_counts":single, "examples":example_families(),
            "zero_depth_pair_graph_count_histogram":verify_graphs(),
            "native_bytes":{"0":0, **{str(w):z[0] for w,z in public.items()}},
            "six_bit_artemis_minus_each_upper":public[6][1]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--menu", action="append", help="repeat with comma-separated catalogue names")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.menu:
        menus = [tuple(sorted({x.strip().lower() for x in s.split(",")})) for s in args.menu]
        if any(not m or not set(m)<=set(NAMES) for m in menus):
            p.error("Each menu needs at least one valid catalogue file")
        families,_ = context()
        print(json.dumps({w:len(patterns(orders,menus)) for w,orders in families.items()}))
    else:
        data = result()
        if args.out:
            args.out.write_bytes((json.dumps(data,indent=2,sort_keys=True)+"\n").encode())
        else:
            assert data == read(HERE/"results.json") or json.loads(json.dumps(data)) == read(HERE/"results.json")
        for name,counts in data["sufficient_and_necessary_messages"].items():
            print(name, *counts.values())
