"""Replay the known-teacher FLE census using only the printed table and Python's standard library."""
import argparse
from collections import Counter
from decimal import Decimal
import gzip
import hashlib
from itertools import combinations, permutations
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))

from triangles import all_triangles, strict_orders

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]/"sources/grouped-decisions/fle-measurements.json"
SOURCE_SHA = "babd3dff35923e34ceb29a7ac761829a163c08563217cae173328558ae8f750c"
SCALE = 100_000
GAMMAS = (780, 10)


def bounds(text):
    value = Decimal(text)
    half = Decimal(1).scaleb(value.as_tuple().exponent)/2
    nums = [(value+offset)*SCALE for offset in (0, -half, half)]
    assert all(x == int(x) for x in nums)
    return tuple(map(int, nums))


def directional(cells, a, b):
    if a == b:
        return (0,0,0)
    return tuple(max(0, *(cells[a][d][i]-cells[b][d][j] for d in range(3)))
                 for i,j in [(0,0),(1,2),(2,1)])


def joined(windows):
    merged = []
    for a,b in sorted(set(windows)):
        if a >= b:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a,b])
    return merged


def enumerate_menus(records, limit, writer=None):
    members = [i for i,row in enumerate(records) if limit is None or Decimal(row["size_decimal_GB"]) <= limit]
    cells = [[bounds(row["kl_nat"][d]) for d in "EWK"] for row in records]
    n = len(members)
    possible_triangles = all_triangles(cells,members)
    order_count = strict_orders(cells,members)
    dirs = [[directional(cells,a,b) for b in members] for a in members]
    pair = {}
    for a,b in combinations(range(n),2):
        # A two-file failure requires opposite strict differences in different corpora.
        # Their largest simultaneous threshold follows by assigning opposite rounding endpoints.
        ca,cb=cells[members[a]],cells[members[b]]
        hi=max(0,*(min(ca[d][2]-cb[d][1], cb[e][2]-ca[e][1]) for d,e in permutations(range(3),2)))
        pair[a,b] = (min(dirs[a][b][0],dirs[b][a][0]), min(dirs[a][b][1],dirs[b][a][1]), hi)
    totals = {str(g):Counter() for g in GAMMAS}
    point, inner, outer = [],[],[]
    point_examples = {}
    by_size = {str(g):{} for g in GAMMAS}
    smallest = {}
    rows_hash = hashlib.sha256()
    printed_hash=hashlib.sha256()
    max_positive_gap = None
    counts = Counter()
    full = None
    for size in range(1,n+1):
        for ids in combinations(range(n),size):
            original = tuple(members[i] for i in ids)
            mask = sum(1<<i for i in original)
            # The same public sources feed both overlapping catalogues.
            regrets = [tuple(max(dirs[a][b][k] for b in ids) for k in range(3)) for a in ids]
            G = tuple(min(x[k] for x in regrets) for k in range(3))
            P = tuple(max((pair[a,b][k] for a,b in combinations(ids,2)),default=0) for k in range(3))
            if size==2:
                G=P
            winner = original[next(i for i,r in enumerate(regrets) if r[0]==G[0])]
            row = (mask,size,winner,*P,*G,G[0]-P[0])
            encoded = (",".join(map(str,row))+"\n").encode("ascii")
            rows_hash.update(encoded)
            printed_hash.update(struct.pack("<H B ii",mask,winner,P[0],G[0]))
            if writer:
                writer.write(encoded)
            counts[str(size)]+=1
            if size>=3:
                point.append((P[0],G[0]))
                inner.append((P[2],G[1]))
                outer.append((P[1],G[2]))
                if max_positive_gap is None or row[-1]>max_positive_gap[-1]:
                    max_positive_gap=row
                if P[0]<G[0]:
                    point_examples.setdefault(str((P[0],G[0])),row)
            if size==n:
                full=row
            for gamma in GAMMAS:
                label=str(gamma)
                flag=P[0]<=gamma<G[0]
                sure=size>=3 and P[2]<=gamma<G[1]
                undecided=size>=3 and not sure and P[1]<=gamma<G[2]
                state="certain" if sure else "open" if undecided else "excluded"
                c=totals[label]
                c["menus"]+=1
                c["printed_witness"]+=int(flag)
                c["printed_pairwise_pass"]+=int(P[0]<=gamma)
                c["printed_menu_pass"]+=int(G[0]<=gamma)
                c["printed_pairwise_and_menu_fail"]+=int(P[0]>gamma and G[0]>gamma)
                c[state]+=1
                bucket=by_size[label].setdefault(str(size),Counter())
                bucket[state]+=1
                bucket["printed_witness"]+=int(flag)
                if flag:
                    smallest.setdefault("printed_"+label,row)
                if sure or undecided:
                    smallest.setdefault(state+"_"+label,row)
    def report(windows):
        return dict(menu_count=sum(a<b for a,b in windows),union=joined(windows))
    # Every witness contains a three-file witness at exactly the same tolerance.
    # Each feasible triangle itself qualifies as a submenu, so the union is exact.
    exact = joined([w for windows in possible_triangles.values() for w in windows])
    joint = {}
    for g in GAMMAS:
        if not any(a<=2*g<b for a,b in exact):
            joint[str(g)] = dict(certain=0,excluded=2**n-1,unresolved=0)
        else:
            joint[str(g)] = dict(certain=totals[str(g)]["certain"],excluded=totals[str(g)]["excluded"],
                                 unresolved=totals[str(g)]["open"])
    return dict(files=members,denominator=2**n-1,by_size=counts,at_gamma=totals,
                by_size_gamma=by_size,joint_rounding_at_gamma=joint,full_menu=full,examples=smallest,
                largest_printed_gap=max_positive_gap,
                triangles=dict(examined=n*(n-1)*(n-2)//6,strict_order_assignments=order_count,
                    orientation_corpus_assignments=2*n*(n-1)*(n-2),feasible=len(possible_triangles),
                    possible_global_gamma_union_doubled_units=exact,
                    endpoint_convention="positive lower endpoint closed, zero lower endpoint open, upper open"),
                continuous=dict(printed=report(point),rounding_inner=report(inner),rounding_outer=report(outer)),
                printed_interval_representatives=point_examples,ledger_sha256=rows_hash.hexdigest(),
                printed_ledger_sha256=printed_hash.hexdigest())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true",help="write the summary used by the paper")
    parser.add_argument("--ledger-dir",type=Path,help="save every subset including negatives as gzip CSV")
    args=parser.parse_args()
    raw=SOURCE.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SOURCE_SHA
    records=json.loads(raw)["records"]
    names=[r["publisher"]+" / "+r["candidate"] for r in records]
    assert len(set(names))==len(names)==16
    report=dict(source_sha256=SOURCE_SHA,units_per_nat=SCALE,file_order=names,
                columns=["original_row_mask","size","point_winner_zero_based","P","P_low","P_high",
                         "G","G_low","G_high","G_minus_P"],catalogues={})
    for label,limit in (("all",None),("120GB",120)):
        if args.ledger_dir:
            args.ledger_dir.mkdir(parents=True,exist_ok=True)
            with (args.ledger_dir/(label+".csv.gz")).open("wb") as sink:
                with gzip.GzipFile(filename="",fileobj=sink,mode="wb",mtime=0) as out:
                    result=enumerate_menus(records,limit,out)
        else:
            result=enumerate_menus(records,limit)
        report["catalogues"][label]=result
    document=(json.dumps(report,indent=2,sort_keys=True,ensure_ascii=False)+"\n").encode()
    path=HERE/"summary.json"
    if args.write:
        path.write_bytes(document)
    else:
        assert path.read_bytes()==document, "Enumeration differs from the frozen receipt"
    for label,item in report["catalogues"].items():
        print(label,item["denominator"],dict(item["at_gamma"]["780"]),item["continuous"],item["examples"])


if __name__=="__main__":
    main()
