"""Rebuild release-gate decisions from native binary64 rows and verify the compact evidence."""
import argparse
import ast
from collections import Counter
from fractions import Fraction
import gzip
import hashlib
from itertools import combinations, permutations
import json
from pathlib import Path
import struct
import sys


HERE = Path(__file__).resolve().parent
EXTERNAL = HERE.parent.parent
GAME = EXTERNAL / "finite-menu-game"
FAMILY = EXTERNAL / "reachable-heads-dec"
TRIAL = EXTERNAL / "block-holdout"
TASKS = ("kl", "top", "joint")
LIMIT = Fraction("0.0078")


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open("rb") as src:
        state = hashlib.sha256()
        for chunk in iter(lambda: src.read(2 ** 22), b""):
            state.update(chunk)
    return state.hexdigest()


def ledger(block, names):
    if block == 147:
        meta = read(FAMILY / "measurement.json")
        assert meta["names"] == names and meta["positions"] == [384, 766]
        body = gzip.decompress((FAMILY / "native-kld.npy.gz").read_bytes())
        assert digest(body) == meta["ledger_npy_sha256"] and body[:8] == b"\x93NUMPY\x01\x00"
        start = 10 + int.from_bytes(body[8:10], "little")
        header = ast.literal_eval(body[10:start].decode("ascii").strip())
        assert header == dict(descr="<f8", fortran_order=False, shape=(383, 7, 7))
        raw = body[start:]
        positions = list(range(384, 767))
        arrays = [meta["bindings"][n]["logits_sha256"] for n in names]
        words = [meta["native_word_streams"][n] for n in names]
    else:
        base = GAME / "cross-ledger"
        receipt = base / f"{block}.json"
        meta = read(receipt)
        cross = read(GAME / "cross.json")
        index = cross["blocks"].index(block)
        assert digest(receipt.read_bytes()) == cross["block_receipts"][index]
        assert meta["block"] == block and meta["names"] == names
        assert meta["prediction_commit"] == cross["prediction_commit"]
        blob = (base / f"{block}.f64.gz").read_bytes()
        assert digest(blob) == meta["compressed_sha256"]
        raw = gzip.decompress(blob)
        assert digest(raw) == meta["raw_sha256"]
        positions = meta["positions"]
        arrays = [meta["array_sha256"][n] for n in names]
        words = meta["native_word_sha256"]
    rows = list(struct.iter_unpack("<49d", raw))
    assert len(rows) == len(positions)
    return positions, arrays, words, rows


def check_native():
    import numpy as np
    sys.path.insert(0, str(FAMILY))
    from inputs import CROSS, ROOT, SUFF, asset
    sys.path.insert(0, str(CROSS))
    from encode import load_frame
    sys.path.insert(0, str(SUFF))
    from native_oracle import SOURCE, ZIG, compiled_oracle
    sys.path.insert(0, str(ROOT / "research/prospective-audit/native/orbits"))
    from check_cpp_writer import compiled_writer

    tops = read(HERE / "tops.json")
    names = tops["names"]
    bindings = read(FAMILY / "measurement.json")["bindings"]
    _, tokens = load_frame()
    count_inputs = count_endpoint = count_top_ids = 0
    with compiled_oracle() as oracle, compiled_writer(SOURCE, ZIG) as (writer, writer_meta):
        assert oracle.metadata == tops["scorer"] and writer_meta == tops["writer"]
        for block in [147, *read(TRIAL / "draw.json")["blocks"]]:
            pos, input_hashes, word_hashes, raw = ledger(block, names)
            row = tops["blocks"][str(block)]
            assert pos == row["positions"] and input_hashes == row["input_sha256"]
            assert word_hashes == row["native_words_sha256"]
            arrays = []
            for i, name in enumerate(names):
                if block == 147:
                    _, path, bound = asset(name)
                    assert bound == bindings[name]
                else:
                    alias = "oct-bartowski" if name == "october-bartowski" else name
                    forward = read(TRIAL / "forwards" / f"{alias}.json")
                    assert forward["weight_sha256"] == bindings[name]["gguf_sha256"]
                    item, = [x for x in forward["arrays"] if x["chunk"] == block]
                    assert item["positions"] == pos and item["sha256"] == input_hashes[i]
                    path = TRIAL / "raw/candidates" / alias / item["file"]
                assert file_digest(path) == input_hashes[i]
                values = np.load(path, allow_pickle=False, mmap_mode="r")
                assert values.shape == (len(pos), 248320) and values.dtype == np.dtype("<f4")
                assert np.array_equal(np.argmax(values, axis=1), row["candidate"][i])
                arrays.append(values)
                count_inputs += 1
            for t, teacher in enumerate(arrays):
                state = hashlib.sha256()
                for k, p in enumerate(pos):
                    encoded = writer(teacher[k])
                    state.update(memoryview(encoded))
                    scale, offset = encoded[:4].view("<f4")
                    scores = encoded[4:].astype("<f4") * scale + offset
                    top = int(np.flatnonzero(scores == scores.max())[0])
                    assert top == row["teacher"][t][k]
                    count_top_ids += 1
                    if k in (0, len(pos)-1):
                        for a, candidate in enumerate(arrays):
                            measurement = oracle.score(candidate[k], encoded, int(tokens[block, p+1]))
                            assert measurement["kld"].hex() == raw[k][7*t+a].hex()
                            assert measurement["same_top"] == (top == row["candidate"][a][k])
                            count_endpoint += 1
                assert state.hexdigest() == word_hashes[t]
            print("Verified native arrays, word digests and two endpoints:", block, flush=True)
    assert count_inputs == 119 and count_endpoint == tops["checked_native_flags"] == 1666
    assert count_top_ids == 6265
    print(f"{count_inputs} input/word digests; {count_top_ids} IDs per role; "
          f"{count_endpoint} native agreement flags and binary64 KL values")


def means(rows):
    averages = [sum(map(Fraction, column)) / len(rows) for column in zip(*rows)]
    return [averages[start:start+7] for start in range(0, 49, 7)]


def answers(block, n, kl, matches, named, baseline):
    out = {t: {} for t in range(7) if not named or t != baseline}
    for t, queries in out.items():
        for a, b in permutations((i for i in range(7) if i != t), 2):
            if named and b != baseline:
                continue
            ok_kl = kl[t][a] - kl[t][b] <= LIMIT
            ok_top = Fraction(matches[t][b] - matches[t][a], n) <= Fraction(1, 200)
            queries[block, a, b] = (ok_kl, ok_top, ok_kl and ok_top)
    return out


def conflict_sets(signatures, field):
    conflicts = set()
    for u, v in combinations(sorted(signatures), 2):
        shared = signatures[u].keys() & signatures[v].keys()
        if any(signatures[u][q][field] != signatures[v][q][field] for q in shared):
            conflicts.add((u, v))
    return conflicts


def color_optimum(vertices, conflicts):
    # Fix vertex order; assign colors in order of first occurrence. Every unlabeled
    # proper coloring of the graph appears once. Record minimum and its multiplicity.
    adjacency = {i: {v if u == i else u for u, v in conflicts if i in (u, v)}
                 for i in vertices}
    order = sorted(vertices, key=lambda i: (-len(adjacency[i]), i))
    labels = {}
    counts = Counter()

    def assign(depth, colors):
        if depth == len(order):
            counts[colors] += 1
            return
        vertex = order[depth]
        used = {labels[x] for x in adjacency[vertex] if x in labels}
        for choice in range(colors + 1):
            if choice not in used:
                labels[vertex] = choice
                assign(depth + 1, max(colors, choice + 1))
                del labels[vertex]

    assign(0, 0)
    k = min(counts)
    return k, counts[k]


def is_valid(cells, edges):
    return all(not any(u in cell and v in cell for u, v in edges) for cell in cells)


def graph_check(signatures, field, old, saved):
    edges = conflict_sets(signatures, field)
    count, multiplicity = color_optimum(signatures, edges)
    listed = {tuple(x["teachers"]) for x in saved["edges"]}
    assert listed == edges and len(listed) == len(saved["edges"])
    for edge in saved["edges"]:
        u, v = edge["teachers"]
        block, a, b, decision_u, decision_v = edge["witness"]
        key = (block, a, b)
        assert decision_u != decision_v
        assert (signatures[u][key][field], signatures[v][key][field]) == (decision_u, decision_v)
    coloring = saved["coloring"]
    assert sorted(x for cell in coloring for x in cell) == sorted(signatures)
    assert is_valid(coloring, edges)
    assert len(coloring) == saved["messages"] == count
    assert saved["bits"] == (count - 1).bit_length()
    assert saved["optimal_partitions"] == multiplicity
    assert saved["old_cells_valid"] == is_valid(old, edges)
    return count


def check_graphs():
    top_path = HERE / "tops.json"
    tops = read(top_path)
    result = read(HERE / "results.json")
    assert digest(top_path.read_bytes()) == result["source_sha256"]
    draw_path = TRIAL / "draw.json"
    draw = read(draw_path)
    cross = read(GAME / "cross.json")
    assert cross["draw_sha256"] == digest(draw_path.read_bytes())
    historical = read(FAMILY / "finite.json")
    names = historical["names"]
    assert names == tops["names"] == result["teacher_names"]
    assert result["kl_limit"] == str(LIMIT) and result["top_limit"] == "1/200"
    assert tops["checked_native_flags"] == 17*2*7**2
    assert len(names) == len(set(names)) == 7
    old = [[names.index(x) for x in cell] for cell in historical["all_nonself"]["by_messages"]["4"]["optimal_cells"]]
    assert old == result["historical_cells"]
    assert cross["blocks"] == draw["blocks"] and len(set(draw["blocks"])) == 16
    blocks = [147, *draw["blocks"]]
    assert set(tops["blocks"]) == {str(b) for b in blocks}
    summary = {}
    for block in blocks:
        row = tops["blocks"][str(block)]
        positions, arrays, words, native = ledger(block, names)
        assert positions == row["positions"] and len(positions) == (383 if block == 147 else 32)
        assert row["input_sha256"] == arrays and row["native_words_sha256"] == words
        assert all(len(streams) == 7 and all(len(stream) == len(positions) and
                   all(type(v) is int and 0 <= v < 248320 for v in stream)
                   for stream in streams) for streams in (row["teacher"], row["candidate"]))
        table = means(native)
        if block == 147:
            unit = historical["score_units_per_nat"]
            assert table == [[Fraction(x, unit) for x in t] for t in historical["score_integer_numerators"]]
        else:
            assert positions == draw["frames"][str(block)]["positions"]
        matches = [[sum(x == y for x, y in zip(t, a)) for a in row["candidate"]]
                   for t in row["teacher"]]
        summary[block] = len(positions), table, matches
    assert set(result["cases"]) == {"any", "named_unsloth"}
    for role, data in result["cases"].items():
        assert set(data["blocks"]) == {str(b) for b in blocks}
        counts = Counter()
        heldout = {task: [] for task in TASKS}
        combined = {}
        for block in blocks:
            by_teacher = answers(block, *summary[block], role == "named_unsloth", names.index("unsloth"))
            saved = data["blocks"][str(block)]
            decisions = [ans for q in by_teacher.values() for ans in q.values()]
            totals = dict(queries=len(decisions), kl_pass=sum(kl for kl, _, _ in decisions),
                          joint_pass=sum(j for _, _, j in decisions),
                          kl_pass_lost=sum(kl and not j for kl, _, j in decisions))
            assert saved["counts"] == totals
            counts.update(totals)
            for field, task in enumerate(TASKS):
                k = graph_check(by_teacher, field, old, saved["tasks"][task])
                if block != 147:
                    heldout[task].append(k)
            for t, queries in by_teacher.items():
                combined.setdefault(t, {}).update(queries)
        common = [graph_check(combined, field, old, data["common"][task])
                  for field, task in enumerate(TASKS)]
        only16 = {t: {q: v for q, v in qs.items() if q[0] != 147} for t, qs in combined.items()}
        common16 = [color_optimum(only16, conflict_sets(only16, f))[0] for f in range(3)]
        movement = Counter((j > k) - (j < k) for k, j in zip(heldout["kl"], heldout["joint"]))
        print(role, "old 147", [data["blocks"]["147"]["tasks"][t]["messages"] for t in TASKS],
              "common across 16", common16, "common across 17", common)
        print("16 per-task frequencies", {t: dict(sorted(Counter(h).items())) for t, h in heldout.items()},
              "joint-minus-KL signs", dict(movement), "total", dict(counts))
        t, u, a, b = (names.index(n) for n in ("target", "target-B", "bartowski", "unsloth"))
        all_old = {v: {q: ans for q, ans in val.items() if q[0] == 147} for v, val in combined.items()}
        assert (t, u) not in conflict_sets(all_old, 0) and (t, u) in conflict_sets(all_old, 2)
        assert all_old[t][147, a, b] == (True, False, False)
        assert all_old[u][147, a, b] == (True, True, True)
    n, table, matches = summary[147]
    for t in (names.index("target"), names.index("target-B")):
        a, b = names.index("bartowski"), names.index("unsloth")
        print("147 witness", names[t], float(table[t][a]-table[t][b]), matches[t][a], matches[t][b], n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true", help="also regenerate from archived FP32 arrays")
    args = parser.parse_args()
    check_graphs()
    if args.native:
        check_native()
