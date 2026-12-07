"""Read-only independent checks using the compact, committed evidence and Python integers."""
import csv
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NATIVE = ROOT / "native"
CONFIGURATIONS = {
    "pythia-160m-50304": "pythia-160m",
    "granite-4.0-350m-100352": "granite-4.0-350m",
    "pythia-160m-50277": "pythia-valid-50277",
}
PRIMARY = tuple(CONFIGURATIONS)[:2]
WIDTHS = (4, 6, 8, 12, 16)
UNITS = (0, 1, 2, 4, 6)
GAMMA = 1e-4
NATIVE_RECEIPT = "92360a82f2bfcd38a091ad04554ed09d349440a67d88beba511c4a9af96c3f11"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_native():
    """Derive directed upper regrets and compare each sealed endpoint with dense differences."""
    predictions = NATIVE / "predictions"
    out = NATIVE / "results"
    receipt = predictions / "packet-only-receipts.json"
    assert digest(receipt) == NATIVE_RECEIPT
    sealed = read(receipt)["evidence_sha256"]
    assert set(sealed) == set(CONFIGURATIONS)
    methods = {f"prefix-{w}" for w in WIDTHS} | {f"matched-rows-{w}" for w in WIDTHS} | {"native16-16"}
    gate = read(out / "native-gate.json")
    gate_cells = {(c["configuration"], c["corpus"]): c for c in gate["cells"]}
    checked = 0
    summaries = []
    aggregate = {w: [0, 0] for w in WIDTHS}
    for config, family in CONFIGURATIONS.items():
        forecast = read(ROOT / "predictions" / family / "predictions.json")
        truth = read(ROOT / "results" / family / "report.json")
        stats = read(out / f"{config}-stats.json")
        assert stats["release_sha256"] == digest(ROOT / "results" / family / "report.json")
        assert stats["packet_receipt_sha256"] == NATIVE_RECEIPT
        assert set(truth["cells"]) == {"gum-dev", "simplewiki"}
        names = truth["names"]
        expected_pairs = {"/".join(pair) for pair in combinations(sorted(names), 2)}
        packets = {}
        for filename, sha in sealed[config].items():
            path = predictions / config / filename
            assert digest(path) == sha
            if filename != "packet-manifest.json":
                packets[path.stem] = read(path)
        assert set(packets) == methods
        with (out / f"{config}-pairs.csv").open(encoding="utf8", newline="") as stream:
            lines = list(csv.DictReader(stream))
        endpoints = {(r["corpus"], r["reader"], r["pair"]): r for r in lines}
        assert len(endpoints) == len(lines) == 2 * len(methods) * len(expected_pairs)
        for corpus, cell in truth["cells"].items():
            docs = cell["per_doc_dense_kl"]
            assert len(docs) == len(cell["doc_ids"]) == cell["N"] == 24
            mean = {name: math.fsum(row[i] for row in docs) / len(docs) for i, name in enumerate(names)}
            assert all(abs(mean[n] - cell["true_mean_dense_kl"][n]) < 1e-13 for n in names)
            best = min(mean, key=lambda n: (mean[n], n))
            assert best == cell["winner"]
            incumbent = forecast["cells"][corpus]["initial"]
            stage_actions = {}
            for method, packet in packets.items():
                physical = packet["cells"][corpus]
                scores = stats["cells"][corpus][method]
                assert set(physical["pair_intervals"]) == expected_pairs and physical["tolerance"] == GAMMA
                regret = dict.fromkeys(names, 0.0)
                material = resolved = 0
                for pair, (lo, hi) in physical["pair_intervals"].items():
                    row = endpoints[corpus, method, pair]
                    a, b = pair.split("/")
                    ia, ib = names.index(a), names.index(b)
                    gap = math.fsum(x[ia] - x[ib] for x in docs) / len(docs)
                    assert row["config"] == config and [float(row["lo"]), float(row["hi"])] == [lo, hi]
                    assert lo <= gap <= hi and int(row["covered"]) == 1
                    direction = int(lo > 0) - int(hi < 0)
                    assert direction == int(row["certificate_sign"])
                    assert direction == 0 or direction * gap > 0
                    assert abs(gap - float(row["true_A_minus_B"])) < 1e-13
                    assert (abs(gap) > GAMMA) == (row["material"] == "True")
                    regret[a] = max(regret[a], hi)
                    regret[b] = max(regret[b], -lo)
                    material += int(abs(gap) > GAMMA)
                    resolved += int(direction != 0)
                    checked += 1
                actions = sorted(n for n in names if regret[n] <= GAMMA)
                assert regret == physical["upper_regret"]
                assert actions == sorted(physical["certified_gamma_actions"]) == sorted(scores["gamma_actions"])
                assert all(mean[n] - mean[best] <= GAMMA for n in actions)
                assert scores["strict_decisions"] == resolved and scores["material_pairs"] == material
                assert scores["coverage_misses"] == scores["strict_wrong"] == 0
                if method.startswith("prefix-"):
                    width = int(method.split("-")[1])
                    stage_actions[width] = actions
                    if config in PRIMARY:
                        aggregate[width][0] += resolved
                        aggregate[width][1] += len(expected_pairs)
            first = next((w for w in WIDTHS if stage_actions[w]), None)
            info = max(mean.values()) - mean[best] > GAMMA
            if config in PRIMARY:
                g = gate_cells[config, corpus]
                assert g["true_winner"] == best and g["first_certified_tested_bits"] == first
                assert g["dense_winner_certified_at_8"] == (best in stage_actions[8])
                assert g["certified_by_8"] == any(stage_actions[w] for w in WIDTHS if w <= 8)
                assert g["informative_cell"] == info
                summaries.append((config, corpus, first, stage_actions[8], info))
            tag = "primary" if config in PRIMARY else "sensitivity"
            print(f"native {tag} {config} {corpus}: first={first}, 8-bit={stage_actions[8]}, "
                  f"incumbent={incumbent}, dense winner={best}")
    assert set(gate_cells) == {(cfg, c) for cfg in PRIMARY for c in ("gum-dev", "simplewiki")}
    counts = sum(first is not None and first <= 8 for _, _, first, _, _ in summaries)
    info = {cfg: any(k == cfg and first is not None and first <= 8 and material
                     for k, _, first, _, material in summaries) for cfg in PRIMARY}
    passed = counts >= 3 and all(info.values())
    assert counts == gate["qualifying_cells_out_of_four"] and info == gate["informative_by_family"]
    assert passed == gate["registered_storage_gate"] and checked == 330
    print(f"native gate={passed}, qualifying={counts}/4, {checked} interval checks, "
          f"primary strict pairs={aggregate}")
    return {"intervals": checked, "qualifying_cells": counts, "passed": passed, "strict_pairs": aggregate}


def totals(table, choices):
    return [sum(doc[level][j] for doc, level in zip(table, choices)) for j in range(len(table[0][0]))]


def no_cheaper_assignment(table, oracle, threshold, optimum):
    """Exact DP over exact spending. A nonnegative projection separates the feasible orthant."""
    witness = oracle["directional_lower_bound_witness"]
    budget, weights = witness["budget"], witness["weights"]
    assert budget == optimum - 1 and budget >= 0
    assert len(weights) == len(table[0][0]) and all(type(w) is int and w >= 0 for w in weights)
    assert any(weights)
    baseline = totals(table, [0] * len(table))
    required = sum(w * (u - threshold) for w, u in zip(weights, baseline))
    values = {0: 0}
    for doc in table:
        updated = {}
        for level, cost in enumerate(UNITS):
            gain = sum(w * (u - v) for w, u, v in zip(weights, doc[0], doc[level]))
            for paid, prior in values.items():
                spent = paid + cost
                if spent <= budget:
                    proposal = prior + gain
                    if spent not in updated or proposal > updated[spent]:
                        updated[spent] = proposal
        values = updated
    best = max(values.values())
    assert best == witness["upper_weighted_gain"] < required == witness["required_weighted_gain"]
    return budget, best, required


def verify_adaptive():
    """Check integer optimality and the actual purchase path without external captures."""
    evidence = NATIVE / "adaptive" / "evidence"
    summary = read(evidence / "summary.json")
    assert digest(evidence.parent / "EXPLORATORY.md") == summary["protocol_sha256"]
    for name, sha in summary["files_sha256"].items():
        assert digest(evidence / name) == sha
    results = {}
    for configuration in PRIMARY:
        family = CONFIGURATIONS[configuration]
        packet_dir = NATIVE / "predictions" / configuration
        manifest = read(packet_dir / "packet-manifest.json")
        sealed = ROOT / "predictions" / family / "predictions.json"
        forecast = read(sealed)
        for corpus in ("gum-dev", "simplewiki"):
            key = family + "-" + corpus
            public = next(c for c in summary["cells"] if c["cell"] == key)
            path = evidence / (key + "-ticks.json")
            data = read(path)
            sim = read(evidence / (key + "-simulated.json"))
            track = read(evidence / (key + "-real-schedule.json"))
            replay = read(evidence / (key + "-real.json"))
            assert digest(path) == sim["source_ticks_sha256"] and digest(sealed) == data["sealed_prediction_sha256"]
            table, docs = data["doc_upper_ticks"], data["document_ids"]
            assert len(set(docs)) == len(docs) == len(table) == 24
            assert docs == forecast["cells"][corpus]["doc_ids"]
            chosen = forecast["cells"][corpus]["initial"]
            assert chosen == data["incumbent"] == public["incumbent"]
            assert sorted(set(forecast["names"]) - {chosen}) == data["rivals"]
            assert all(len(doc) == len(WIDTHS) and all(len(u) == len(data["rivals"]) for u in doc) for doc in table)
            assert all(type(x) is int for doc in table for level in doc for x in level)
            assert all(all(a >= b for a, b in zip(left, right)) for doc in table for left, right in zip(doc, doc[1:]))
            n, v = data["nrows"], data["vocab"]
            assert n == 4 * len(docs) and v == manifest["vocab"] and data["row_grid"] == 1 << 40
            threshold = (n << 40) // 10000
            spec = manifest["cells"][corpus]
            assert data["source_packet_sha256_by_public_prefix"] == spec["prefix_sha256"]
            start = 44 + 8 * n
            prefix = {w: start + n * ((v * w + 7) // 8) for w in WIDTHS}
            assert prefix == {int(w): b for w, b in spec["prefix_bytes"].items()}
            assert prefix[4] == data["initial_bytes"] == public["initial_bytes"] == replay["initial_bytes"]
            oracle = sim["hindsight_oracle"]
            assert oracle == public["oracle"] and oracle["exact"]
            assignment = oracle["assignment"]
            assert len(assignment) == len(docs) and all(type(s) is int and s in range(len(UNITS)) for s in assignment)
            upper = totals(table, assignment)
            optimum = sum(UNITS[s] for s in assignment)
            assert max(upper) <= threshold == oracle["integer_threshold"] and upper == oracle["final_upper_ticks"]
            assert optimum == oracle["upper_units"] == oracle["lower_units"]
            assert optimum * v == oracle["upper_added_bytes"] == oracle["lower_added_bytes"]
            assert prefix[4] + optimum * v == oracle["upper_total_bytes"] == oracle["lower_total_bytes"]
            bound, achieved, needed = no_cheaper_assignment(table, oracle, threshold, optimum)
            for s, stage in enumerate(sim["uniform_stages"]):
                w = WIDTHS[s]
                all_docs = totals(table, [s] * len(docs))
                assert stage["upper_ticks"] == all_docs and stage["bits"] == w
                assert stage["total_bytes"] == prefix[w] and stage["added_bytes"] == prefix[w] - prefix[4]
                passes = max(all_docs) <= threshold
                assert passes == stage["passed"] == (chosen in read(packet_dir / f"prefix-{w}.json")["cells"][corpus]["certified_gamma_actions"])
            assert public["uniform"] == sim["uniform_stop"] == next(s for s in sim["uniform_stages"] if s["passed"])
            # Corpus selection sorts eligible documents by this public hash before capture.
            order = sorted(docs, key=lambda name: hashlib.sha256(f"prospective-cache-v1|{corpus}|{name}".encode()).digest())
            levels = [0] * len(docs)
            purchases, events = track["actual_purchases"], replay["events"]
            assert purchases == track["schedule"][:len(purchases)] and len(purchases) == len(events)
            for (i, s), event in zip(purchases, events):
                assert max(totals(table, levels)) > threshold and 0 <= i < len(docs) and s == levels[i] + 1
                assert event["id"] == docs[i] and event["bits"] == WIDTHS[s]
                size = 4 * ((v * (WIDTHS[s] - WIDTHS[s-1]) + 7) // 8)
                assert event["length"] == size and event["offset"] == prefix[WIDTHS[s-1]] + order.index(docs[i]) * size
                assert event["offset"] + size <= prefix[WIDTHS[s]]
                levels[i] = s
            final = totals(table, levels)
            extra = v * sum(UNITS[level] for level in levels)
            assert final == replay["final_upper_ticks"] == track["final_upper_ticks"] and max(final) <= threshold
            assert replay["passed"] and extra == sum(e["length"] for e in events) == replay["added_bytes"]
            assert extra == v * track["cost_units"] == public["first_replay"]["additional"]
            assert extra + prefix[4] == replay["total_bytes"] == public["first_replay"]["total"]
            assert len(events) + 1 == replay["range_count_including_initial"] == public["first_replay"]["ranges"]
            print(f"adaptive {key}: feasible optimum={optimum} units; at {bound} units "
                  f"projected gain {achieved} < {needed}; actual ranges={len(events)+1}, total bytes={replay['total_bytes']}")
            results[key] = optimum
    assert len(summary["cells"]) == len(results) == 4
    return results


if __name__ == "__main__":
    verify_native()
    verify_adaptive()
