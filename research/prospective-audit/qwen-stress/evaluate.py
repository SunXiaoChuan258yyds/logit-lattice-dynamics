"""Preregistered packet-only prediction and independently sealed full-width dense reveal."""
import argparse
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent
sys.path[:0] = [str(AUDIT), str(AUDIT / "native"), str(AUDIT.parents[1] / "experiments")]
import panel_reader
import predict as sparse
import released_readers
from market_score import RECORD, SCALE, certificate_packet, certified_softmax, opened_bounds
from native_intervals import WIDTHS
from panel_io import UNIT_BITS, WIRE
from paired_reference import normalized

FAMILY = "qwen3.5-0.8b"
CORPUS = "simplewiki"
NAMES = ("artemis", "importance", "rom", "static", "unsloth")
VOCAB = 248320
ROWS = 96
POSITIONS = (64, 80, 96, 112)
GAMMA = 1e-4
DEN = ROWS * SCALE
TAU = DEN // 10000
PAIRS = tuple(combinations(NAMES, 2))
HEAD_BYTES = ROWS * 512 * RECORD.itemsize
QEVAL_BYTES = ROWS * (128 * 12 + 4)


def read(path):
    return json.loads(path.read_bytes())


def source_digests():
    dependencies = [
        HERE / "evaluate.py", AUDIT / "predict.py", AUDIT / "released_readers.py",
        *(AUDIT / "native" / (name + ".py") for name in
          ("panel_reader", "panel_io", "progressive", "native_intervals", "certify_native")),
        *(AUDIT.parents[1] / "experiments" / (name + ".py") for name in
          ("market_score", "paired_reference", "verified_storage")),
    ]
    return {p.name: sparse.digest(p) for p in dependencies}


def local_input(folder, name):
    path = folder / name
    if path.is_symlink() or path.resolve().parent != folder.resolve():
        raise ValueError("Unexpected public input location: " + name)
    return path


def validate_meta(meta, ids):
    if (meta.get("family") != FAMILY or meta.get("valid") != VOCAB or
            sorted(meta.get("names", [])) != list(NAMES)):
        raise ValueError("Family, candidate set or full output width differs from the protocol")
    if len(ids) != 24 or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != 24:
        raise ValueError("Expected 24 unique frozen string article IDs")
    actual = [(r["corpus"], r["id"], r["position"]) for r in meta["rows"]]
    if actual != [(CORPUS, article, pos) for article in ids for pos in POSITIONS]:
        raise ValueError("Unaligned article IDs, corpus or zero-based positions")


def candidates(root):
    arrays, hashes = {}, {}
    for name in NAMES:
        path = local_input(root, name + ".npy")
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if a.shape != (ROWS, VOCAB) or a.dtype.str != "<f4":
            raise ValueError("Expected a 96 by 248320 FP32 matrix: " + name)
        arrays[name], hashes[name] = a, sparse.digest(path)
    return arrays, hashes


def verify_native_manifest(path, meta_hash):
    m = read(path)
    if (m["family"] != FAMILY or m["meta_sha256"] != meta_hash or m["vocab"] != VOCAB or
            set(m["cells"]) != {CORPUS}):
        raise ValueError("Unexpected native panel manifest")
    c = m["cells"][CORPUS]
    if (c["native_file"] != "cell-0.u16" or c["progressive_file"] != "cell-0.rbp" or
            c["absolute_rows"] != list(range(ROWS))):
        raise ValueError("Unexpected native file or row order")
    size = WIRE.size + 8 * ROWS
    for b, increment in zip(WIDTHS, UNIT_BITS):
        size += ROWS * ((VOCAB * increment + 7) // 8)
        if c["prefix_bytes"][str(b)] != size:
            raise ValueError("Invalid cumulative native payload size")
    if c["native_bytes"] != size or c["progressive_bytes"] != size:
        raise ValueError("Full-width native sizes differ from wire format")
    for key in ("native_file", "progressive_file"):
        if local_input(path.parent, c[key]).stat().st_size != size:
            raise ValueError("Native file size mismatch")
    return m


def pick(scores, feasible):
    return min(feasible, key=lambda n: (scores[n], n))


def uniform_scores(packet, z):
    ids, ticks = packet["id"], packet["ticks"]
    if (np.any(ids >= z.shape[1]) or len(np.unique(ids)) != len(ids) or
            np.any(ticks > SCALE) or np.any(ticks[1:] > ticks[:-1]) or sum(map(int, ticks)) > SCALE):
        raise ValueError("Invalid published top-512 IDs or ticks")
    head = ticks.astype(float) / SCALE
    active = head > 0
    mass = 1.0 - float(head.sum())
    mask = np.ones(z.shape[1], dtype=bool)
    mask[ids] = False
    logq = normalized(z)
    # Same uniform completion as predict.point_scores, without computing unrelated completions.
    entropy = float(head[active] @ np.log(head[active]))
    tail_entropy = mass * math.log(mass) if mass else 0.0
    return (entropy - logq[:, ids] @ head + tail_entropy
            - mass * (math.log(int(mask.sum())) + logq[:, mask].mean(axis=1)))


def sparse_read(root, arrays, articles):
    path = local_input(root, "head512.bin")
    if path.stat().st_size != HEAD_BYTES:
        raise ValueError("Incorrect top-512 packet size")
    packets = np.fromfile(path, dtype=RECORD).reshape(ROWS, 512)
    scores = []
    doc_ticks = np.zeros((len(articles), len(NAMES), len(NAMES)), dtype=np.int64)
    for i, packet in enumerate(packets):
        z = np.stack([arrays[n][i] for n in NAMES]).astype(float)
        if not np.isfinite(z).all() or np.max(np.abs(z)) > 4096:
            raise ValueError("Candidate outside audited range")
        scores.append(uniform_scores(packet, z))
        doc_ticks[i // 4] += sparse.row_pair_ticks(packet, z)
    upper_ticks = doc_ticks.sum(axis=0)
    mean_uniform = dict(zip(NAMES, map(float, np.mean(np.reshape(scores, (24, 4, len(NAMES))), axis=1).mean(axis=0))))
    ranked = sorted(NAMES, key=lambda n: (mean_uniform[n], n))
    first, second = map(NAMES.index, ranked[:2])
    order = sorted(range(len(articles)), key=lambda i: (
        -int(doc_ticks[i, first, second] + doc_ticks[i, second, first]), articles[i]))
    return {
        "bytes_read": HEAD_BYTES, "packet_sha256": sparse.digest(path), "denominator": DEN,
        "tolerance_ticks": TAU,
        "mean_uniform_kl": mean_uniform, "uniform_runner_up": ranked[1],
        "registered_article_order": [articles[i] for i in order],
        "article_upper_ticks_in_manifest_order": doc_ticks.tolist(),
        "per_article_uniform_kl": np.mean(np.reshape(scores, (24, 4, len(NAMES))), axis=1).tolist(),
        "upper_ticks": {a: dict(zip(NAMES, map(int, row))) for a, row in zip(NAMES, upper_ticks)},
        "pair_intervals": {a + "/" + b: [
            -int(upper_ticks[j, i]) / DEN, int(upper_ticks[i, j]) / DEN]
            for (i, a), (j, b) in combinations(enumerate(NAMES), 2)},
    }


def native_read(root, packet_dir, out):
    methods = {}
    for mode, bits in [*((m, b) for b in WIDTHS for m in ("prefix", "matched-rows")), ("native16", 16)]:
        r = panel_reader.run(root / "meta.json", root, packet_dir, out, mode, bits)
        methods[f"{mode}-{bits}"] = r["cells"][CORPUS]
    return methods


def article_means(scores):
    return {n: math.fsum(d[n] for d in scores.values()) / len(scores) for n in NAMES}


def risk(intervals, choice, feasible):
    values = [0.]
    for rival in feasible:
        if rival == choice:
            continue
        a, b = sorted([choice, rival])
        lo, hi = intervals[a + "/" + b]
        values.append(hi if a == choice else -lo)
    return max(values)


def sparse_risk(packet, action, feasible):
    ticks = max(packet["upper_ticks"][action][n] for n in feasible)
    return ticks, ticks / DEN


def get_budgets(models):
    sizes = {n: models[n]["bytes"] for n in NAMES}
    if any(type(v) is not int or v <= 0 for v in sizes.values()):
        raise ValueError("Missing or invalid committed GGUF file size")
    return [(s, [n for n in NAMES if sizes[n] <= s]) for s in sorted(set(sizes.values()))]


def evidence_track(requests, top, native):
    """One cache serves the whole frontier; its cost is paid once."""
    top_ticks = max(sparse_risk(top, action, group)[0] for action, group in requests)
    by_width = {str(b): max(risk(native[f"prefix-{b}"]["pair_intervals"], a, g)
                            for a, g in requests) for b in WIDTHS}
    return {"sparse_upper_ticks": top_ticks, "sparse_upper": top_ticks / DEN,
            "sparse_certified": top_ticks <= TAU, "native_upper_by_bits": by_width}


def costs(track, native, selector, trivial):
    """Warm teacher bytes, with and without acquiring the prespecified public action."""
    caps = {b: native[f"prefix-{b}"]["bytes_read"] for b in WIDTHS}
    first = next((b for b in WIDTHS if track["native_upper_by_bits"][str(b)] <= GAMMA), None)
    selector_bytes = HEAD_BYTES if selector == "uniform" else QEVAL_BYTES

    def record(pass_, stop, sparse_bytes=0, prefix_bytes=0):
        proof = sparse_bytes + prefix_bytes
        extra = 0 if trivial or (selector == "uniform" and sparse_bytes) else selector_bytes
        return {"certified": pass_, "censored": not pass_, "stop": stop, "top512_bytes": sparse_bytes,
                "native_prefix_bytes": prefix_bytes, "proof_bytes_given_action": proof,
                "bytes_including_action_selection": proof + extra}

    if trivial:
        zero = record(True, "singleton")
        return {mode: zero for mode in ("sparse_only", "native_progressive", "sparse_then_progressive", "sparse_then_8")}
    sparse_record = record(track["sparse_certified"], "top512", HEAD_BYTES)
    native_record = record(first is not None, f"prefix-{first or 16}", prefix_bytes=caps[first or 16])
    if track["sparse_certified"]:
        progressive, static8 = sparse_record, sparse_record
    else:
        progressive = record(first is not None, f"prefix-{first or 16}", HEAD_BYTES, caps[first or 16])
        static8 = record(track["native_upper_by_bits"]["8"] <= GAMMA, "prefix-8", HEAD_BYTES, caps[8])
    return {"sparse_only": sparse_record, "native_progressive": native_record,
            "sparse_then_progressive": progressive, "sparse_then_8": static8}


def action_report(requests, top, native, selector):
    track = evidence_track(requests, top, native)
    track["policies"] = costs(track, native, selector, all(len(g) == 1 for _, g in requests))
    return track


def frontier(budgets, top, native, qeval_scores):
    uniform = top["mean_uniform_kl"]
    full_action = pick(uniform, NAMES)
    selections = {"uniform": [], "qeval128": [], "global_uniform_when_feasible": []}
    levels = []
    for size, group in budgets:
        level = {"gguf_budget_bytes": size, "feasible": group, "actions": {}}
        for selector, scores in (("uniform", uniform), ("qeval128", qeval_scores)):
            action = pick(scores, group)
            requests = [(action, group)]
            selections[selector].extend(requests)
            level["actions"][selector] = {"candidate": action, **action_report(requests, top, native, selector)}
        level["global_uniform_feasible"] = full_action in group
        if full_action in group:
            request = [(full_action, group)]
            selections["global_uniform_when_feasible"].extend(request)
            level["global_uniform"] = {"candidate": full_action, **action_report(request, top, native, "uniform")}
        else:
            level["global_uniform"] = None
        levels.append(level)
    curves = {k: action_report(v, top, native, "qeval128" if k == "qeval128" else "uniform")
              for k, v in selections.items()}
    curves["global_uniform_when_feasible"].update(
        candidate=full_action, feasible_budgets=[s for s, g in budgets if full_action in g],
        infeasible_budgets=[s for s, g in budgets if full_action not in g])
    return {"levels": levels, "simultaneous": curves}


def audit_policy_bytes(root, packet_dir, manifest, top, trace, bits):
    cell = manifest["cells"][CORPUS]
    data = (root / "head512.bin").read_bytes()
    h = hashlib.sha256(data).hexdigest()
    if h != top["packet_sha256"] or len(data) != HEAD_BYTES:
        raise ValueError("Changed top-512 stream")
    events = [{"file": "head512.bin", "offset": 0, "bytes": len(data), "sha256": h}]
    if not trace["sparse_certified"]:
        previous = 0
        hashed = hashlib.sha256()
        with (packet_dir / cell["progressive_file"]).open("rb") as f:
            for b in bits:
                end = cell["prefix_bytes"][str(b)]
                part = f.read(end - previous)
                hashed.update(part)
                if len(part) != end - previous or hashed.hexdigest() != cell["prefix_sha256"][str(b)]:
                    raise ValueError("Invalid progressive bytes at permitted stage")
                events.append({"file": cell["progressive_file"], "bits": b, "offset": previous,
                               "bytes": len(part), "prefix_sha256": hashed.hexdigest()})
                previous = end
                if trace["native_upper_by_bits"][str(b)] <= GAMMA:
                    break
    return events


def predict(a):
    root = a.capture
    frozen = read(a.articles)
    ids = [row["id"] for row in frozen["articles"]]
    meta = read(local_input(root, "meta.json"))
    validate_meta(meta, ids)
    arrays, hashes = candidates(root)
    mh = sparse.digest(root / "meta.json")
    frozen_digest = sparse.digest(a.articles)
    if meta["manifest_sha256"] != frozen_digest:
        raise ValueError("Capture did not use the supplied frozen input manifest")
    for name in NAMES:
        receipt = read(local_input(root, name + "-capture.json"))
        if (receipt["model"] != name or receipt["array_sha256"] != hashes[name] or
                receipt["meta_sha256"] != mh or receipt["gguf_sha256"] != frozen["models"][name]["sha256"]):
            raise ValueError("Candidate capture receipt mismatch: " + name)
    manifest_path = local_input(a.native_packets, "packet-manifest.json")
    manifest = verify_native_manifest(manifest_path, mh)
    budgets = get_budgets(frozen["models"])
    if a.qeval_packet.stat().st_size != QEVAL_BYTES:
        raise ValueError("Incorrect qeval-128 packet size")
    packet_receipt = local_input(a.native_packets.parent, "packet-receipt.json")
    producer = read(packet_receipt)
    expected = {"teacher_sha256": manifest["teacher_sha256"], "meta_sha256": mh,
                "strict_top512_sha256": sparse.digest(local_input(root, "head512.bin")),
                "qeval128_sha256": sparse.digest(a.qeval_packet), "qeval_source_sha256": released_readers.QHASH,
                "native_manifest_sha256": sparse.digest(manifest_path)}
    if any(producer.get(k) != v for k, v in expected.items()):
        raise ValueError("Published packet receipt disagrees with public inputs")
    top = sparse_read(root, arrays, ids)
    qeval = released_readers.read_packet(root, meta, "qeval", 128, a.qeval_packet, a.qeval_source)
    q_scores = article_means(qeval["per_doc_scores"][CORPUS])
    qeval["mean_kl"] = q_scores
    native = native_read(root, a.native_packets, a.output / "native")
    curve = frontier(budgets, top, native, q_scores)
    primary = curve["levels"][-1]["actions"]["uniform"]
    events = {}
    for policy_name, stages in (("sparse_then_progressive", WIDTHS), ("sparse_then_8", (8,))):
        events[policy_name] = audit_policy_bytes(root, a.native_packets, manifest, top, primary, stages)
        if sum(e["bytes"] for e in events[policy_name]) != primary["policies"][policy_name]["proof_bytes_given_action"]:
            raise ValueError("Physical reads disagree with prospective byte policy")
    width_summary = {}
    for b in WIDTHS:
        checkpoint = native[f"prefix-{b}"]
        actions = checkpoint["certified_gamma_actions"]
        width_summary[str(b)] = {"certified_actions": actions, "count": len(actions),
                                 "any_certified": bool(actions), "fixed_certified": primary["candidate"] in actions}
    def first(key):
        return next((b for b in WIDTHS if width_summary[str(b)][key]), None)
    prediction = {"format": 1, "family": FAMILY, "corpus": CORPUS, "names": NAMES, "valid": VOCAB,
                  "article_ids": ids, "positions": POSITIONS, "gamma": GAMMA, "near_tie_cutoff": 5 * GAMMA,
                  "inputs_sha256": {"frozen_inputs": frozen_digest, "meta": mh, "candidates": hashes,
                                    "packet_receipt": sparse.digest(packet_receipt),
                                    "native_manifest": sparse.digest(manifest_path),
                                    "native_producer_teacher": manifest["teacher_sha256"],
                                    "qeval_source": sparse.digest(a.qeval_source)},
                  "method_sha256": source_digests(), "strict_top512": top, "qeval128": qeval, "native": native,
                  "primary": {"uniform_incumbent": primary["candidate"], "prefix_by_bits": width_summary,
                              "first_any_bits": first("any_certified"), "first_fixed_bits": first("fixed_certified"),
                              "conditional_on_both_codecs_available": True, "policies": primary["policies"],
                              "physical_policy_reads": events},
                  "gguf_frontier": curve}
    sparse.dump(a.output / "predictions.json", prediction)
    print(json.dumps({"prediction_sha256": sparse.digest(a.output / "predictions.json")}), flush=True)


def dense_scores(teacher, arrays, packets, article_ids):
    if teacher.shape != (ROWS, VOCAB) or teacher.dtype.str != "<f4":
        raise ValueError("Dense array differs from registered full output shape or type")
    scores = []
    for i, row in enumerate(teacher):
        if not np.isfinite(row).all() or np.max(np.abs(row)) > 4096:
            raise ValueError("Unsupported teacher logits")
        if certificate_packet(row, 512).tobytes() != packets[i].tobytes():
            raise ValueError(f"Sealed top-512 packet not reproduced at row {i}")
        lp = normalized(row)
        p = np.exp(lp)
        scores.append([float(np.sum(p * (lp - normalized(arrays[n][i])), dtype=np.float64)) for n in NAMES])
    doc_scores = np.asarray(scores).reshape(24, 4, len(NAMES)).mean(axis=1)
    return {article: dict(zip(NAMES, map(float, vals))) for article, vals in zip(article_ids, doc_scores)}


def sign(x):
    return int(x > 0) - int(x < 0)


def gap_map(scores):
    return {a + "/" + b: scores[a] - scores[b] for a, b in PAIRS}


def action_outcome(choice, feasible, truth):
    best = pick(truth, feasible)
    regret = truth[choice] - truth[best]
    return {"choice": choice, "regret": regret, "strict_error": regret > 0,
            "material_error": regret > GAMMA, "agrees_with_dense_id_tiebreak": choice == best}


def fp32_continuation(pred, teacher, arrays):
    """Reopen in the sealed sparse order, intersecting each opened bound with its sparse bound."""
    top = pred["strict_top512"]
    ids = pred["article_ids"]
    action = pred["primary"]["uniform_incumbent"]
    j = NAMES.index(action)
    by_doc = np.asarray(top["article_upper_ticks_in_manifest_order"], dtype=np.int64)
    running = by_doc[:, j, :].sum(axis=0)
    order = top["registered_article_order"]
    costs = pred["primary"]["policies"]
    events, trajectory = [], [running.tolist()]
    doc_bytes = 4 * VOCAB * 4
    for article in order:
        if max(running) <= TAU:
            break
        d = ids.index(article)
        opened = np.zeros(len(NAMES), dtype=np.int64)
        for i in range(4 * d, 4 * d + 4):
            z = [arrays[n][i].astype(float) for n in NAMES]
            teacher_prob = certified_softmax(teacher[i])
            logz = [certified_softmax(v)[2] for v in z]
            for k in range(len(NAMES)):
                if k != j:
                    _, hi = opened_bounds(teacher_prob, z[j], z[k], logz[j], logz[k])
                    opened[k] += sparse.ticks(hi, True)
        running = running - by_doc[d, j] + np.minimum(by_doc[d, j], opened)
        events.append({"article": article, "bytes": doc_bytes})
        trajectory.append(running.tolist())
    passed = int(max(running)) <= TAU
    prefix = costs["sparse_then_progressive"]
    fallback = not prefix["certified"]
    return {"incumbent": action, "bytes_per_fp32_article": doc_bytes, "sparse_order": order,
            "ordered_rivals": NAMES, "sparse_then_fp32": {
                "opened_articles": len(events), "events": events, "upper_ticks_after_each_budget": trajectory,
                "certified": passed, "censored": not passed, "teacher_bytes": HEAD_BYTES + len(events) * doc_bytes},
            "sparse_then_progressive_then_fp32": {
                "prefix_stop": prefix["stop"], "enters_fp32_fallback": fallback,
                "opened_articles": len(events) if fallback else 0,
                "events": events if fallback else [], "certified": not fallback or passed,
                "censored": fallback and not passed,
                "teacher_bytes": prefix["proof_bytes_given_action"] + int(fallback) * len(events) * doc_bytes}}


def point_stats(scores, truth, predicted_gaps=None):
    if not scores:
        return None
    gd = gap_map(truth)
    gp = gap_map(scores) if predicted_gaps is None else predicted_gaps
    material = [k for k in gd if abs(gd[k]) > GAMMA]
    return {**action_outcome(pick(scores, NAMES), NAMES, truth), "mean_scores": scores,
            "predicted_pair_gaps": gp, "material_pairs": len(material), "pairs": len(gd),
            "mae": math.fsum(abs(gp[k] - gd[k]) for k in gd) / len(gd),
            "sign_errors": sum(sign(gp[k]) != sign(v) for k, v in gd.items()),
            "material_sign_errors": sum(sign(gp[k]) != sign(gd[k]) for k in material),
            "material_reversals": sum(gp[k] * gd[k] < 0 for k in material),
            "material_predicted_ties": sum(gp[k] == 0 for k in material)}


def interval_stats(intervals, certified, truth):
    gd = gap_map(truth)
    if set(intervals) != set(gd):
        raise ValueError("Expected all ten directed A-minus-B intervals")
    covered, decided, wrong, decided_material = [], [], [], []
    for k, g in gd.items():
        lo, hi = intervals[k]
        if lo > hi:
            raise ValueError("Inverted interval: " + k)
        if lo <= g <= hi:
            covered.append(k)
        direction = -1 if hi < 0 else int(lo > 0)
        if direction:
            decided.append(k)
            if sign(g) != direction:
                wrong.append(k)
            if abs(g) > GAMMA:
                decided_material.append(k)
    winner = pick(truth, NAMES)
    return {"pairs": len(gd), "coverage_misses": [k for k in gd if k not in covered],
            "strict_decided_count": len(decided), "strict_decided_pairs": decided, "strict_wrong_pairs": wrong,
            "material_pairs": sum(abs(g) > GAMMA for g in gd.values()), "material_decided": len(decided_material),
            "certified_gamma_actions": certified,
            "false_gamma_actions": [n for n in certified if truth[n] - truth[winner] > GAMMA],
            "dense_winner_gamma_certified": winner in certified}


def dense_frontier(curve, truth):
    results = []
    for level in curve["levels"]:
        g = level["feasible"]
        ranked = sorted(g, key=lambda n: (truth[n], n))
        second = ranked[1] if len(g) > 1 else None
        gap = truth[second] - truth[ranked[0]] if second else None
        results.append({"gguf_budget_bytes": level["gguf_budget_bytes"], "feasible": g,
                        "dense_kl": {n: truth[n] for n in g}, "winner": ranked[0], "runner_up": second,
                        "runner_up_gap": gap, "near_tie": None if second is None else gap <= 5 * GAMMA,
                        "gap_le_gamma": None if second is None else gap <= GAMMA,
                        "gamma_lt_gap_le_five_gamma": None if second is None else GAMMA < gap <= 5 * GAMMA,
                        "actions": {k: {**v, **action_outcome(v["candidate"], g, truth)}
                                    for k, v in level["actions"].items()},
                        "global_uniform_feasible": level["global_uniform_feasible"],
                        "global_uniform": ({**level["global_uniform"],
                                            **action_outcome(level["global_uniform"]["candidate"], g, truth)}
                                           if level["global_uniform_feasible"] else None)})
    simultaneous = {}
    for key, track in curve["simultaneous"].items():
        if key == "global_uniform_when_feasible":
            actions = [(track["candidate"], v["feasible"]) for v in results if v["global_uniform_feasible"]]
        else:
            actions = [(v["actions"][key]["candidate"], v["feasible"]) for v in results]
        worst = max(action_outcome(a, g, truth)["regret"] for a, g in actions)
        simultaneous[key] = {**track, "max_dense_regret": worst, "dense_tolerance_met": worst <= GAMMA}
    return {"levels": results, "simultaneous": simultaneous}


def reveal(a):
    ps = sparse.digest(a.predictions)
    if ps != a.prediction_sha256.lower():
        raise ValueError("Prediction file differs from the externally sealed SHA-256")
    pred = read(a.predictions)
    if pred["method_sha256"] != source_digests():
        raise ValueError("Reader or scorer changed since prediction")
    root, bound = a.capture, pred["inputs_sha256"]
    meta_path = local_input(root, "meta.json")
    if sparse.digest(meta_path) != bound["meta"]:
        raise ValueError("Changed capture metadata")
    validate_meta(read(meta_path), pred["article_ids"])
    arrays, hashes = candidates(root)
    if hashes != bound["candidates"]:
        raise ValueError("Changed candidate array")
    head = local_input(root, "head512.bin")
    top = pred["strict_top512"]
    if sparse.digest(head) != top["packet_sha256"]:
        raise ValueError("Top-512 packet changed after prediction")
    teacher_sha = sparse.digest(a.teacher)
    if teacher_sha != bound["native_producer_teacher"]:
        raise ValueError("Teacher is not the array bound by the producer")
    teacher = np.load(a.teacher, mmap_mode="r", allow_pickle=False)
    packets = np.fromfile(head, dtype=RECORD).reshape(ROWS, 512)
    docs = dense_scores(teacher, arrays, packets, pred["article_ids"])
    truth = article_means(docs)
    rank = sorted(NAMES, key=lambda n: (truth[n], n))
    gap = truth[rank[1]] - truth[rank[0]]
    native = {}
    for method, c in pred["native"].items():
        intervals = c["pair_intervals"]
        mids = {k: (lo + hi) * .5 for k, (lo, hi) in intervals.items()}
        native[method] = {**interval_stats(intervals, c["certified_gamma_actions"], truth),
                          "bytes_read": c["bytes_read"], "opened_rows": c["opened_rows"],
                          "native_point": point_stats(c["b13032_truncated_point_kl"], truth),
                          "bin_center": point_stats(c["bin_center_cross_entropy"], truth),
                          "interval_midpoint": point_stats(c["projected_interval_midpoint"], truth, mids)}
    sparse_cert = [n for n in NAMES if max(top["upper_ticks"][n].values()) <= TAU]
    top_interval = interval_stats(top["pair_intervals"], sparse_cert, truth)
    audits = [top_interval, *native.values()]
    result = {"family": FAMILY, "corpus": CORPUS, "valid": VOCAB, "rows": ROWS, "articles": len(docs),
              "predictions_sha256": ps, "teacher_sha256": teacher_sha, "gamma": GAMMA,
              "per_article_dense_kl": docs, "mean_dense_kl": truth,
              "actual_pair_gaps_A_minus_B": gap_map(truth), "winner": rank[0], "runner_up": rank[1],
              "runner_up_gap": gap, "near_tie": gap <= 5 * GAMMA, "gap_le_gamma": gap <= GAMMA,
              "gamma_lt_gap_le_five_gamma": GAMMA < gap <= 5 * GAMMA,
              "qeval128": point_stats(pred["qeval128"]["mean_kl"], truth),
              "strict_top512": {"uniform": point_stats(top["mean_uniform_kl"], truth), **top_interval},
              "native": native,
              "primary": {**pred["primary"], "registered_fp32_accounting": fp32_continuation(pred, teacher, arrays),
                          "fixed_dense_regret": truth[pred["primary"]["uniform_incumbent"]] - truth[rank[0]],
                          "near_tolerance_and_8bit_fixed_certified": (
                              gap <= 5 * GAMMA and pred["primary"]["prefix_by_bits"]["8"]["fixed_certified"]),
                          "dense_winner_gamma_certified_at_8":
                          rank[0] in pred["native"]["prefix-8"]["certified_gamma_actions"],
                          "dense_winner_strict_certified_at_8":
                          rank[0] in pred["native"]["prefix-8"]["certified_strict_winners"]},
              "gguf_frontier": dense_frontier(pred["gguf_frontier"], truth),
              "all_intervals_and_gamma_certificates_valid": all(
                  not (v["coverage_misses"] or v["strict_wrong_pairs"] or v["false_gamma_actions"]) for v in audits)}
    a.output.mkdir(parents=True, exist_ok=True)
    sparse.dump(a.output / "results.json", result)
    print(json.dumps({"results_sha256": sparse.digest(a.output / "results.json"),
                      "all_intervals_and_gamma_certificates_valid": result["all_intervals_and_gamma_certificates_valid"]}))
    if not result["all_intervals_and_gamma_certificates_valid"]:
        raise ArithmeticError("Observed certificate or interval failure; see the retained reveal report")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    forecast = sub.add_parser("predict")
    for name in ("capture", "native-packets", "qeval-packet", "qeval-source", "articles", "output"):
        forecast.add_argument("--" + name, type=Path, required=True)
    scoring = sub.add_parser("reveal")
    for name in ("capture", "teacher", "predictions", "output"):
        scoring.add_argument("--" + name, type=Path, required=True)
    scoring.add_argument("--prediction-sha256", required=True)
    args = parser.parse_args()
    (predict if args.operation == "predict" else reveal)(args)
