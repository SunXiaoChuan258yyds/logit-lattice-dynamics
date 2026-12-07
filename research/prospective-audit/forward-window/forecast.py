"""Packet-only forecasts for the registered procurement window.

The separate prepare-matched command accepts the pinned teacher and no candidate.
A forecast specification gives family, packet_dir, matched_packets (width to path),
candidates (event ID to file_sha256, capture_path, capture_sha256, published_utc,
file_bytes, producer), and menus (ID to two/three event IDs). All input paths in
the specification are relative to its location, or absolute. qeval_source is
optional. The public lock/reveal driver authenticates the roster before scoring.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent
sys.path[:0] = [str(AUDIT / "publisher-transfer"), str(AUDIT / "external-tasks")]
from study import QEV
from reader import evaluate
from read_packets import full, midpoint, prefix, selection
from market_score import certified_softmax
from paired_reference import normalized
from panel_reader import raw_consumer
from peak_support import contrast_with_partitions
from released_readers import qeval, write_packet

WIDTHS = (4, 6, 8, 12, 16)
ACTIONS = ("qeval128", "matched_qeval", "midpoint", "full_point", "certified", "fallback")
PINS = {"budgets.json": "7462d13510b3188f07db90e2e323094e01241c270f36127fd088dad7864de6ab",
        "baseline.json": "3fc0125b7348ff2546b9b3f1d716f2198ce7419d9f36571fb27faff458cdcacb"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checked_json(path, expected):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, f"Digest differs: {path}")
    return json.loads(raw)


def registered(filename):
    return checked_json(HERE / filename, PINS[filename])


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()


def install_new(tmp, target):
    # Same filesystem, atomic creation, with no overwrite even if another process won.
    os.link(tmp, target)


def fresh_json(path, obj):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(encode(obj))
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        install_new(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def prepare_matched(family, teacher, out_dir, source=QEV):
    schedule = registered("budgets.json")
    plan = schedule["families"][family]
    tick = time.perf_counter()
    require(digest(source) == schedule["writer_source_sha256"], "Upstream serializer digest differs")
    require(digest(teacher) == plan["teacher_sha256"], "Teacher digest differs from registration")
    rows = np.load(teacher, mmap_mode="r", allow_pickle=False)
    require(rows.shape == (plan["n"], plan["v"]) and rows.dtype.str == "<f4", "Teacher array differs")
    teacher_auth_seconds = time.perf_counter() - tick
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "matched-manifest.json"
    old = json.loads(manifest.read_bytes()) if manifest.exists() else None
    records = {}
    for b in WIDTHS:
        key = str(b)
        tier = plan["tiers"][key]
        path = out_dir / f"matched-{b}.bin"
        n, v = rows.shape
        k = min(v - 1, (tier["cap_bytes"] // n - 4) // 12)
        require(k == tier["k"] and n * (12*k + 4) == tier["actual_bytes"], "Width schedule differs")
        production = None
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=out_dir, delete=False) as f:
                tmp = Path(f.name)
            try:
                start = time.perf_counter()
                write_packet(rows, "qeval", k, tmp, source)
                production = time.perf_counter() - start
                require(tmp.stat().st_size == tier["actual_bytes"] and digest(tmp) == tier["sha256"],
                        f"Upstream writer differs at {b} bits")
                install_new(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        require(path.stat().st_size == tier["actual_bytes"] and digest(path) == tier["sha256"],
                f"Stored width differs at {b} bits")
        record = dict(file=path.name, k=k, bytes=path.stat().st_size, sha256=tier["sha256"])
        if old is not None:
            previous = old["packets"][key]
            require(all(previous.get(x) == y for x, y in record.items()), "Existing manifest differs")
            production = previous["production_seconds"]
        records[key] = dict(record, production_seconds=production)
    result = dict(family=family, teacher_sha256=plan["teacher_sha256"], teacher_bytes=teacher.stat().st_size,
                  writer_source_sha256=schedule["writer_source_sha256"], budgets_sha256=PINS["budgets.json"],
                  teacher_auth_seconds=teacher_auth_seconds, packets=records,
                  standalone_archive_bytes=sum(r["bytes"] for r in records.values()))
    if old is not None:
        require(all(old.get(k) == v for k, v in result.items() if k != "teacher_auth_seconds"),
                "Existing preparation receipt differs")
        return old
    fresh_json(manifest, result)
    return result


def score_qeval(path, width, expected_hash, expected_size, rows, n, runtime):
    torch, api = runtime
    size = 0
    acc = hashlib.sha256()
    scores = {name: [] for name in rows}
    require(expected_size == n * (12 * width + 4), "qeval width/size mismatch")
    with path.open("rb") as f:
        for row in range(n):
            block = f.read(12 * width + 4)
            require(len(block) == 12 * width + 4, "Short fixed-width qeval record")
            size += len(block)
            acc.update(block)
            ids = np.frombuffer(block, "<i8", width).copy()
            lp = np.frombuffer(block, "<f4", width, 8 * width).copy()
            tail = np.frombuffer(block, "<f4", 1, 12 * width).copy().reshape(())
            head = api["CachedPosition"](*[torch.from_numpy(a).unsqueeze(0) for a in (ids, lp, tail)])
            for name, candidate in rows.items():
                v = torch.from_numpy(candidate[row].copy()).unsqueeze(0).log_softmax(-1)
                value, _ = api["topk_kl"](head, v)
                value = float(value.item())
                require(math.isfinite(value), "Nonfinite upstream qeval score")
                scores[name].append(value)
        require(not f.read(1) and size == expected_size and acc.hexdigest() == expected_hash,
                "Fixed-width qeval packet length or digest differs")
    return {k: math.fsum(v)/n for k, v in scores.items()}, size


def utc(s):
    d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    require(d.tzinfo is not None, "Publication time must have an offset")
    return d.astimezone(timezone.utc)


def metadata(names, candidates, producers):
    r = {k: candidates[k] for k in names}
    policies = dict(earliest=min(names, key=lambda x: (utc(r[x]["published_utc"]), x)),
                    smallest=min(names, key=lambda x: (r[x]["file_bytes"], x)),
                    largest=min(names, key=lambda x: (-r[x]["file_bytes"], x)))
    for producer in sorted(producers):
        policies["fixed/" + producer] = min((n for n in names if r[n]["producer"] == producer), default=None)
    return policies


def load_capture(name, item, base, family, docs, v):
    path = base / item["capture_path"]
    cap = checked_json(path, item["capture_sha256"])
    modern = "status" in cap
    if modern:
        import enrollment
        require(cap["event_key"] == name and cap["family"] == family and
                cap["file_sha256"] == item["file_sha256"] and cap["file_bytes"] == item["file_bytes"] and
                cap["registered_rows_sha256"] == registered("baseline.json")["teacher_rows_sha256"] and
                cap["threads"] == 4, "Capture event, row registration or family differs")
        started = checked_json(path.with_name("started.json"), cap["started_sha256"])
        fields = ("schema", "family", "event_key", "file_sha256", "file_bytes", "signature", "roster_commit",
                  "roster_sha256", "threads", "registered_rows_sha256")
        require(all(started[k] == cap[k] for k in fields), "Wrong attempt or roster binding")
        if cap["status"] == "failed":
            require(isinstance(cap.get("error"), str) and cap["error"], "Unexplained capture failure")
            return None, dict(status="failed", capture_sha256=item["capture_sha256"],
                              reason=cap["error"])
        require(cap["status"] == "complete" and cap["runtime_sha256"] == enrollment.DLL_LLAMA_SHA and
                cap["runtime_files_sha256"]["ggml-base.dll"] == enrollment.DLL_BASE_SHA,
                "Incomplete capture or wrong CPU runtime")
        pre = checked_json(path.with_name("preflight.json"), cap["preflight_sha256"])
        require(pre["signature"] == cap["signature"] and pre["status"] == "compatible" and
                pre["file_sha256"] == cap["file_sha256"], "Modern identity preflight differs")
        cases = enrollment.expected_cases(family)
    else:
        require(path.name == "complete.json", "Historical capture must use complete.json")
        pre = checked_json(path.with_name("preflight.json"), cap["preflight"])
        require(pre["file_sha256"] == item["file_sha256"] and pre["valid"] == v and
                pre["catalogue_token_sha256"] == pre["official_token_sha256"] and pre["vocab_differences"] == 0,
                "Historical preflight does not bind the candidate or its vocabulary")
    require(item.get("status", "ok") != "failed", "Failed candidate bound to a successful capture")
    arr = []
    size = 0
    require(len(cap["documents"]) == len(docs), "Document count differs")
    for i, (d, (case, tokens, pos)) in enumerate(zip(cap["documents"], docs)):
        if modern:
            require(all(d.get(k) == val for k, val in cases[i].items()), "Candidate input tokens/positions differ")
        else:
            require(d["file_sha256"] == item["file_sha256"], "Historical candidate identity differs")
        mark = json.loads(path.with_name(case + ".receipt.json").read_bytes())
        require(mark == d, "Per-document receipt differs")
        require(d["case"] == case and
                d["n_tokens"] == tokens and d["n_positions"] == len(pos), "Candidate source rows differ")
        f = path.with_name(case + ".npy")
        require(f.stat().st_size == d["bytes"] and digest(f) == d["sha256"], "Candidate array digest differs")
        z = np.load(f, mmap_mode="r", allow_pickle=False)
        require(z.shape == (len(pos), v) and z.dtype.str == "<f4", "Candidate array shape or dtype differs")
        for row in z:
            require(np.isfinite(row).all(), "Nonfinite candidate capture")
            arr.append(row)
        size += d["bytes"]
    return arr, dict(status="ok", capture_sha256=item["capture_sha256"], file_sha256=item["file_sha256"],
                     candidate_array_bytes=size, forward_seconds=sum(d["seconds"] for d in cap["documents"]))


def choose(scores, names):
    return min(names, key=lambda n: (scores[n], n))


def failed_tier(t):
    return dict(cap_bytes=t["cap_bytes"], actions=dict.fromkeys(ACTIONS), bytes=dict.fromkeys(ACTIONS, 0),
                action_status=dict.fromkeys(ACTIONS, "capture_failed"))


def classify_tier(names, scores, qcost, matchcost, fullcost, prefix_size, cap, decision, stop, bits, k):
    q = choose(scores["qeval128"], names)
    direct_ok = fullcost <= cap
    # Frozen midpoint consumes prefix only. It could also buy qeval128 under the same hard cap.
    actions = dict(qeval128=q, matched_qeval=choose(scores["matched_qeval"], names),
                   midpoint=choose(scores["midpoint"], names),
                   full_point=choose(scores["full_point"], names) if direct_ok else None,
                   certified=decision["pick"], fallback=decision["pick"] or q)
    spend = dict(qeval128=qcost, matched_qeval=matchcost, midpoint=prefix_size,
                 full_point=fullcost if direct_ok else 0, certified=qcost+stop[1], fallback=qcost+stop[1])
    status = {m: "released" for m in ACTIONS}
    if not direct_ok:
        status["full_point"] = "over_cap"
    if decision["pick"] is None:
        status["certified"] = "abstained"
        status["fallback"] = "qeval_after_abstention"
    require(all(0 <= x <= cap for x in spend.values()), "Overspent registered cap")
    return dict(cap_bytes=cap, matched_k=k, matched_unused_bytes=cap-matchcost, actions=actions, bytes=spend,
                action_status=status, direct_required_bytes=fullcost, certificate_stage=stop[0], decision=decision)

def read_inputs(spec, base):
    family = spec["family"]
    plan = registered("budgets.json")["families"][family]
    baseline = registered("baseline.json")
    folder = base / spec["packet_dir"]
    pins = baseline["teacher_packets"]
    root = f"packets/{family}/all/"
    m = checked_json(folder/"manifest.json", pins[root+"manifest.json"])
    meta = checked_json(folder/"meta.json", pins[root+"meta.json"])
    reg = checked_json(AUDIT/"chronological-release/rows.json", baseline["teacher_rows_sha256"])
    if family == "qwen":
        docs = [(d["case"], d["n_tokens"], d["positions0"]) for d in reg[family]]
    else:
        docs = [("onnx", len(reg[family]["tokens"]), reg[family]["positions0"])]
    require(m["n"] == plan["n"] and m["v"] == meta["valid"] == plan["v"] and not meta["names"],
            "Frozen dimensions or case metadata differ")
    require(meta["rows"] == [dict(id=f"{c}/{i}", corpus=family) for c, _, pos in docs for i in pos],
            "Packet rows differ from registered causal positions")
    require(m["meta"] == pins[root+"meta.json"] and m["native_sha256"] == pins[root+"native.bin"] and
            m["qeval_sha256"] == pins[root+"qeval.bin"] == plan["qeval128_sha256"], "Packet identity differs")
    prefix_path = folder/"prefix.bin"
    require(digest(prefix_path) == pins[root+"prefix.bin"], "Whole prefix object digest differs")
    for b in WIDTHS:
        key = str(b)
        t = plan["tiers"][key]
        require(m["prefix"][key]["bytes"] + plan["qeval128_bytes"] == t["cap_bytes"] and
                t["k"] == min(m["v"]-1, (t["cap_bytes"] // m["n"] - 4)//12), "Cap or matched width differs")
    require(set(spec["matched_packets"]) == {str(b) for b in WIDTHS}, "Five matched widths required")
    return plan, folder, m, docs


def prefix_midpoints(heads, codes, bits, rows):
    values = {name: [] for name in rows}
    for i in range(len(heads)):
        logs = {name: [normalized(z[i])] for name, z in rows.items()}
        result = midpoint([heads[i]], [codes[i]], bits, logs)
        for name in rows:
            values[name].append(result[name])
    return {name: math.fsum(v)/len(v) for name, v in values.items()}


def pair_intervals(heads, codes, bits, rows, partitions, pairs, previous):
    out = {}
    for a, b in pairs:
        tick = time.perf_counter()
        # evaluate consumes each ordered contrast once. Keeping both coordinates
        # per row for every pair would require gigabytes on the Qwen panel.
        parts = (contrast_with_partitions(x.astype(float), y.astype(float), p, q)
                 for x, y, p, q in zip(rows[a], rows[b], partitions[a], partitions[b]))
        result = evaluate(heads, codes, bits, rows, [a, b], parts, True, a, previous.get((a, b)))
        low, high = result["interval"]
        require(math.isfinite(low) and math.isfinite(high) and low <= high, "Nonfinite or empty certificate")
        out[a, b] = dict(interval=[low, high], used_normalizer=result["mass_requested"],
                         unavailable=result["mass_unavailable_rows"], elapsed_seconds=time.perf_counter()-tick)
    return out


def operational_menu(folder, manifest, plan, names, rows, partitions, runtime):
    """Read the qeval default and one forward-only prefix stream, stopping at first release."""
    tick = time.perf_counter()
    cpu = time.process_time()
    panel = {name: rows[name] for name in names}
    points, qcost = score_qeval(folder/"qeval.bin", 128, plan["qeval128_sha256"], plan["qeval128_bytes"],
                                panel, manifest["n"], runtime)
    default = choose(points, names)
    previous = {}
    pairs = list(combinations(names, 2))
    trace = {}
    stream = prefix(folder/"prefix.bin", manifest)
    try:
        for bits, heads, codes, consumed in stream:
            detail = pair_intervals(heads, codes, bits, panel, partitions, pairs, previous)
            previous = {pair: r["interval"] for pair, r in detail.items()}
            decision = selection(names, previous, default)
            trace[str(bits)] = dict(decision=decision, teacher_bytes=qcost+consumed, prefix_bytes=consumed,
                                    wall_seconds=time.perf_counter()-tick, cpu_seconds=time.process_time()-cpu)
            if decision["pick"] is not None:
                break
    finally:
        stream.close()
    return dict(qeval_bytes=qcost, qeval_pick=default, stages=trace, teacher_bytes=qcost+consumed,
                cache_state="Candidate mappings, candidate partitions and reader runtime already initialized")


def forecast(spec, base_dir):
    start = time.perf_counter()
    cpu_start = time.process_time()
    require(__debug__, "Run without -O: frozen readers use assertion checks")
    base = Path(base_dir)
    family = spec["family"]
    plan, folder, m, docs = read_inputs(spec, base)
    items = spec["candidates"]
    allmenus = spec["menus"]
    require(items and allmenus, "No candidates or menus")
    used = set()
    producers = {item["producer"] for item in items.values()} | set(spec.get("producers", []))
    for name, item in items.items():
        require(name and item["producer"] and isinstance(item["file_bytes"], int) and item["file_bytes"] > 0,
                "Invalid event metadata")
        utc(item["published_utc"])
    for names in allmenus.values():
        require(isinstance(names, list) and len(names) in (2, 3) and len(set(names)) == len(names) and
                all(n in items for n in names), "Menu must contain two/three distinct registered events")
        used.update(names)
    require(used == set(items), "Input candidates and menu union differ")
    rows = {}
    receipts = {}
    for name in sorted(items):
        r, desc = load_capture(name, items[name], base, family, docs, m["v"])
        receipts[name] = desc
        if r is not None:
            rows[name] = r
    menus = {}
    alive = {}
    for key, names in allmenus.items():
        failed = [n for n in names if n not in rows]
        menus[key] = dict(names=list(names), metadata=metadata(names, items, producers), status="failed" if failed else "ok",
                          failures=failed, tiers={})
        if failed:
            menus[key]["tiers"] = {str(b): failed_tier(plan["tiers"][str(b)]) for b in WIDTHS}
        else:
            alive[key] = sorted(names)
    result = dict(family=family, menus=menus, candidates=receipts, pair_traces={}, stages={},
                  budgets_sha256=PINS["budgets.json"], baseline_sha256=PINS["baseline.json"],
                  byte_accounting="Standalone physical content bytes per menu and method; shared score-pass reads and authentication listed separately.",
                  prefix_authentication_bytes=(folder/"prefix.bin").stat().st_size,
                  public_metadata_bytes=(folder/"manifest.json").stat().st_size+(folder/"meta.json").stat().st_size)
    if not alive:
        result.update(packet_score_pass_bytes=0, wall_seconds=time.perf_counter()-start,
                      cpu_seconds=time.process_time()-cpu_start)
        return result
    needed = set(n for names in alive.values() for n in names)
    rows = {n: rows[n] for n in sorted(needed)}
    source = base / spec.get("qeval_source", QEV)
    runtime = qeval(source)
    n = m["n"]
    t = time.perf_counter()
    q, qc = score_qeval(folder/"qeval.bin", 128, plan["qeval128_sha256"], plan["qeval128_bytes"], rows, n, runtime)
    result["qeval128"] = dict(scores=q, bytes=qc, sha256=plan["qeval128_sha256"], seconds=time.perf_counter()-t)
    t = time.perf_counter()
    heads, codes, cost = full(folder/"native.bin", m)
    require(cost == plan["full_code_bytes"], "Direct native file size differs")
    stock = {name: math.fsum(raw_consumer(z[i], heads[i], codes[i]) for i in range(n))/n for name, z in rows.items()}
    require(all(math.isfinite(s) for s in stock.values()), "Nonfinite direct native score")
    result["full_point"] = dict(scores=stock, bytes=cost, sha256=m["native_sha256"], seconds=time.perf_counter()-t)
    del heads, codes
    t = time.perf_counter()
    partitions = {name: [certified_softmax(x)[2] for x in z] for name, z in rows.items()}
    result["partition_seconds"] = time.perf_counter()-t
    for menu, names in alive.items():
        menus[menu]["operational"] = operational_menu(folder, m, plan, names, rows, partitions, runtime)
    pairs = sorted({p for names in alive.values() for p in combinations(names, 2)})
    result["pair_traces"] = [dict(names=list(pair), stages={}) for pair in pairs]
    previous = {}
    stopped = {}
    stream = prefix(folder/"prefix.bin", m)
    match_volume = 0
    for expected_bits in WIDTHS:
        t = time.perf_counter()
        bits, heads, codes, prefix_size = next(stream)
        unpack_seconds = time.perf_counter()-t
        require(bits == expected_bits, "Unexpected native prefix order")
        key = str(bits)
        tier = plan["tiers"][key]
        t = time.perf_counter()
        matched, charge = score_qeval(base/spec["matched_packets"][key], tier["k"], tier["sha256"],
                                     tier["actual_bytes"], rows, n, runtime)
        match_seconds = time.perf_counter()-t
        match_volume += charge
        t = time.perf_counter()
        mids = prefix_midpoints(heads, codes, bits, rows)
        require(all(math.isfinite(s) for s in mids.values()), "Nonfinite midpoint")
        mid_seconds = time.perf_counter()-t
        detail = pair_intervals(heads, codes, bits, rows, partitions, pairs, previous)
        previous = {pair: r["interval"] for pair, r in detail.items()}
        for entry, pair in zip(result["pair_traces"], pairs):
            entry["stages"][key] = detail[pair]
        result["stages"][key] = dict(matched_scores=matched, matched_sha256=tier["sha256"], matched_k=tier["k"],
                                     matched_bytes=charge, matched_seconds=match_seconds, midpoint_scores=mids,
                                     midpoint_seconds=mid_seconds, prefix_bytes=prefix_size,
                                     prefix_sha256=m["prefix"][key]["sha256"], unpack_step_seconds=unpack_seconds)
        scores = dict(qeval128=q, matched_qeval=matched, midpoint=mids, full_point=stock)
        for menu, names in alive.items():
            default = choose(q, names)
            bounds = {pair: previous[pair] for pair in combinations(names, 2)}
            visible = selection(names, bounds, default)
            if visible["pick"] is not None and menu not in stopped:
                stopped[menu] = (visible, (bits, prefix_size))
            effective, stage = stopped.get(menu, (visible, (bits, prefix_size)))
            record = classify_tier(names, scores, qc, charge, cost, prefix_size, tier["cap_bytes"],
                                   effective, stage, bits, tier["k"])
            replay = menus[menu]["operational"]["stages"][str(stage[0])]
            require(replay["decision"] == effective and replay["teacher_bytes"] == record["bytes"]["certified"],
                    "Stopped operational read and independently replayed cap disagree")
            record["diagnostic_decision_at_cap"] = visible
            menus[menu]["tiers"][key] = record
    stream.close()
    diagnostic = qc+cost+prefix_size+match_volume
    operational = sum(menus[k]["operational"]["teacher_bytes"] for k in alive)
    result.update(packet_score_pass_bytes=diagnostic+operational, diagnostic_pass_bytes=diagnostic,
                  operational_pass_bytes=operational,
                  wall_seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu_start)
    return result


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__)
    if args[:1] == ["prepare-matched"]:
        p.add_argument("--family", choices=("qwen", "gpt2"), required=True)
        p.add_argument("--teacher", type=Path, required=True)
        p.add_argument("--out-dir", type=Path, required=True)
        p.add_argument("--qeval-source", type=Path, default=QEV)
        a = p.parse_args(args[1:])
        prepare_matched(a.family, a.teacher, a.out_dir, a.qeval_source)
    else:
        p.add_argument("--input", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        a = p.parse_args(args)
        raw = a.input.read_bytes()
        binding = hashlib.sha256(raw).hexdigest()
        if a.out.exists():
            raise FileExistsError(a.out)
        try:
            result = forecast(json.loads(raw), a.input.parent)
        except Exception as exc:
            # This is an integrity/runtime failure of the forecast attempt, never an
            # enrolled capture failure, a certificate abstention or a numerical result.
            error = dict(kind="failed_forecast_attempt", input_sha256=binding,
                         error_type=type(exc).__name__, error=str(exc))
            with tempfile.NamedTemporaryFile(prefix=a.out.name+".failure-", suffix=".json",
                                             dir=a.out.parent, delete=False) as receipt:
                receipt.write(encode(error))
            print(f"Failure receipt: {receipt.name}", file=sys.stderr)
            raise
        result["input_sha256"] = binding
        fresh_json(a.out, result)


if __name__ == "__main__":
    main()
