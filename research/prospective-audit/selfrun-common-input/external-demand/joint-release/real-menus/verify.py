"""Exact confusability graphs for three binary release queries on frozen native measurements."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
GAME = HERE.parent.parent / "finite-menu-game"
sys.path.insert(0, str(GAME))
from game import members, partitions
from transfer import ledgers


def read(path):
    return json.loads(path.read_bytes())


def freeze(path, obj):
    blob = (json.dumps(obj, ensure_ascii=True, indent=2) + "\n").encode()
    if path.exists():
        assert path.read_bytes() == blob
    else:
        path.write_bytes(blob)


def solve(vertices, edges, frozen):
    mask = sum(1 << i for i in vertices)
    edge_masks = [sum(1 << i for i in pair) for pair in edges]
    valid = {cell for cell in range(1,mask+1)
             if cell & mask == cell and all(cell & edge != edge for edge in edge_masks)}
    for size in range(1,len(vertices)+1):
        solutions = [p for p in partitions(mask,size) if all(cell in valid for cell in p)]
        if solutions:
            break
    coloring = min(solutions)
    return dict(messages=len(coloring), bits=(len(coloring)-1).bit_length(),
                coloring=[members(cell) for cell in coloring], optimal_partitions=len(solutions),
                old_cells_valid=all((cell & mask)==0 or (cell & mask) in valid for cell in frozen),
                edges=[dict(teachers=list(pair), witness=w) for pair,w in sorted(edges.items())])


def build():
    names, unit, tables, frozen, others = ledgers()
    source = read(HERE/"tops.json")
    assert source["names"] == names and source["checked_native_flags"] == 17*2*49
    assert {int(b) for b in source["blocks"]} == set(tables)
    cases = {}
    named = names.index("unsloth")
    for role in ("any", "named_unsloth"):
        vertices = tuple(t for t in range(7) if role == "any" or t != named)
        pairs = [q for q in permutations(range(7),2) if role == "any" or q[1] == named]
        union = {task:{} for task in ("kl", "top", "joint")}
        per_block = {}
        for block in [147, *others]:
            row = source["blocks"][str(block)]
            teacher, candidate = row["teacher"], row["candidate"]
            n = len(row["positions"])
            assert all(len(ids)==n and all(type(v) is int and 0<=v<248320 for v in ids)
                       for ids in [*teacher,*candidate])
            if block == 147:
                refs = read(GAME.parent/"reachable-heads-dec"/"measurement.json")
                assert row["input_sha256"] == [refs["bindings"][s]["logits_sha256"] for s in names]
                assert row["native_words_sha256"] == [refs["native_word_streams"][s] for s in names]
                assert row["positions"] == list(range(384,767))
            else:
                refs = read(GAME/"cross-ledger"/(str(block)+".json"))
                assert row["input_sha256"] == [refs["array_sha256"][s] for s in names]
                assert row["native_words_sha256"] == refs["native_word_sha256"]
                assert row["positions"] == refs["positions"]
            matches = [[sum(a==b for a,b in zip(ts,cs)) for cs in candidate] for ts in teacher]
            counts = Counter()
            edges = {task:{} for task in union}
            for q in pairs:
                a, b = q
                decisions = {}
                for t in vertices:
                    if t in q:
                        continue
                    gap = tables[block][t][a] - tables[block][t][b]
                    kl = gap*10000 <= 78*unit
                    top = (matches[t][b]-matches[t][a])*200 <= n
                    decisions[t] = dict(kl=kl, top=top, joint=kl and top)
                    counts["queries"] += 1
                    counts["kl_pass"] += int(kl)
                    counts["joint_pass"] += int(kl and top)
                    counts["kl_pass_lost"] += int(kl and not top)
                for t,u in combinations(decisions,2):
                    for task in union:
                        if decisions[t][task] != decisions[u][task]:
                            witness = [block,a,b,int(decisions[t][task]),int(decisions[u][task])]
                            edges[task].setdefault((t,u),witness)
                            union[task].setdefault((t,u),witness)
            assert counts["queries"] == (210 if role=="any" else 30)
            assert counts["kl_pass_lost"] == counts["kl_pass"]-counts["joint_pass"]
            per_block[str(block)] = dict(counts=dict(counts),
                tasks={key:solve(vertices,pairs_,frozen) for key,pairs_ in edges.items()})
        cases[role] = dict(blocks=per_block, common={key:solve(vertices,es,frozen) for key,es in union.items()})
    return dict(teacher_names=names, witness_columns=["block","file","comparator","first_teacher_pass","second_teacher_pass"],
                historical_cells=[members(c) for c in frozen], source_sha256=sha256((HERE/"tops.json").read_bytes()).hexdigest(),
                kl_limit=str(Fraction(78,10000)), top_limit=str(Fraction(1,200)), cases=cases)


def main():
    result = build()
    freeze(HERE/"results.json",result)
    for role,c in result["cases"].items():
        print(role, "common", {task:r["messages"] for task,r in c["common"].items()})
        for task in c["common"]:
            old = c["blocks"]["147"]["tasks"][task]
            others = [b["tasks"][task] for k,b in c["blocks"].items() if k!="147"]
            print(task, "old messages", old["messages"], "frozen valid", old["old_cells_valid"],
                  "other messages", dict(sorted(Counter(o["messages"] for o in others).items())))
        print("KL-only passes lost",sum(row["counts"]["kl_pass_lost"] for row in c["blocks"].values()))


if __name__ == "__main__":
    main()
