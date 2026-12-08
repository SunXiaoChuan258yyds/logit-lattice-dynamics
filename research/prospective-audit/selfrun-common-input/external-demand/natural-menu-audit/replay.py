"""Replay all registered menu roles from the 408 position-wise binary64 score tables."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
N = 6
ALL = (1 << N) - 1
MEMBERS = [[i for i in range(N) if mask >> i & 1] for mask in range(ALL + 1)]
MENUS = [m for m in range(1, ALL) if m.bit_count() >= 2]
PAIRS = [m for m in MENUS if m.bit_count() == 2]
TRIPLES = [m for m in MENUS if m.bit_count() == 3]
GAMMA = Fraction(1, 10000)
MATERIAL = Fraction(1, 5000)


def source(label):
    meta = json.loads((HERE / (label + ".json")).read_bytes())
    blob = gzip.decompress((HERE / (label + ".f64.gz")).read_bytes())
    assert sha256(blob).hexdigest() == meta["ledger_sha256"]
    rows = list(struct.iter_unpack("<36d", blob))
    assert len(rows) == len(meta["documents"]) and len(rows)*36 == meta["row_scores"]
    return meta, rows


def average(rows):
    sums = [sum(Fraction(v) for v in col) for col in zip(*rows)]
    common = max(s.denominator for s in sums)
    scale = common*len(rows)
    vals = [int(s * common) for s in sums]
    return [vals[i:i+N] for i in range(0,N*N,N)], scale


def one_group(label, docs, score_rows):
    table, scale = average(score_rows)
    eligible = {}
    for d in MENUS:
        choices = MEMBERS[d]
        regret = [[table[t][a]-min(table[t][b] for b in choices) for a in choices] for t in range(N)]
        for c in range(1, ALL+1):
            ts = MEMBERS[c & ~d]
            eligible[c,d] = (min(max(regret[t][i] for t in ts) for i in range(len(choices)))
                             if ts else 0)

    def record(c, d, pairs):
        lower = max(eligible[c,q] for q in pairs)
        upper = eligible[c,d]
        return dict(cell=c, menu=d, binary=lower, full=upper,
                    signed_gap=upper-lower, positive=upper>lower,
                    registered=lower*GAMMA.denominator <= scale*GAMMA.numerator < upper*GAMMA.denominator,
                    material=(upper-lower)*MATERIAL.denominator >= scale*MATERIAL.numerator)

    all_cells = []
    for c in range(1,ALL+1):
        best = max(MENUS,key=lambda d:eligible[c,d])
        assert eligible[c,best] == max(eligible[c,d] for d in PAIRS+TRIPLES)
        all_cells.append(record(c,best,PAIRS))
    restricted = [record(ALL^d,d,[q for q in PAIRS if q&d==q]) for d in TRIPLES]
    return dict(unit=label, documents=list(dict.fromkeys(docs)), positions=len(docs), scale=scale,
                table=table, complete=all_cells, restricted=restricted)


def build():
    gm, gum = source("gum")
    results = dict(gum=[], tiny=[])
    names = {"gum":gm["names"]}
    def include(family, kind, label, ids, rows):
        rec = one_group(label, ids, rows)
        rec["kind"] = kind
        results[family].append(rec)

    include("gum","pooled","all",gm["documents"],gum)
    for d,row in zip(gm["documents"],gum):
        include("gum","document",d,[d],[row])
    doc_ids, all_rows = [], []
    for n in range(1,9):
        label=f"panel-{n:02d}"
        meta, rows = source(label)
        names["tiny"] = meta["names"]
        ids = meta["documents"]
        include("tiny","batch",label,ids,rows)
        for i in range(0,48,4):
            assert len(set(ids[i:i+4])) == 1
            include("tiny","document",ids[i],ids[i:i+4],rows[i:i+4])
        doc_ids.extend(ids)
        all_rows.extend(rows)
    assert len(set(doc_ids)) == 96
    include("tiny","pooled","all",doc_ids,all_rows)
    return names, results


def counts(rows, key):
    out = Counter()
    best = None
    for r in rows:
        out["units"] += 1
        examples = [v for v in r[key] if v["positive"]]
        out["role_tests"] += len(r[key])
        out["positive_units"] += bool(examples)
        for v in examples:
            out["positive_roles"] += 1
            out["at_registered"] += v["registered"]
            out["material"] += v["material"]
            out["both"] += v["registered"] and v["material"]
            out["reference_in_cell"] += bool(v["cell"] & 1)
            gap = Fraction(v["signed_gap"], r["scale"])
            if best is None or best[0] < gap:
                best = (gap, r, v)
    return out, best


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--write",action="store_true", help="Write the exact compressed catalogue of all audits.")
    args = cli.parse_args()
    names, results = build()
    out = HERE/"audit.json.gz"
    data = (json.dumps(dict(names=names, results=results),separators=(",",":"))+"\n").encode()
    if args.write and not out.exists():
        out.write_bytes(gzip.compress(data,mtime=0))
    if out.exists():
        assert gzip.decompress(out.read_bytes()) == data
    print("family unit catalogue units tests positive-units positive-roles at-1e-4 material both historical-reference-in-positive-role max-increment")
    for family, rows in results.items():
        for kind in ("pooled","batch","document"):
            units = [r for r in rows if r["kind"]==kind]
            if not units:
                continue
            for key in ("complete","restricted"):
                c, best = counts(units, key)
                ks = ("units","role_tests","positive_units","positive_roles","at_registered","material","both","reference_in_cell")
                print(family,kind,key,*(c[k] for k in ks),format(float(best[0]) if best else 0,".12g"))
                if best:
                    gap, r, v = best
                    lo = Fraction(v["binary"],r["scale"])
                    hi = Fraction(v["full"],r["scale"])
                    print("  witness",r["unit"],[names[family][i] for i in MEMBERS[v["cell"]]],
                          [names[family][i] for i in MEMBERS[v["menu"]]],float(lo),float(hi))
    print("audit_sha256",sha256(data).hexdigest())


if __name__ == "__main__":
    main()
