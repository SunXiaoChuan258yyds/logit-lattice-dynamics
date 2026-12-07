"""Account for independently produced teacher archives and shared candidate capture costs.

family_bill takes the chronological-release raw root, the common matched-packet
root (with gpt2 and qwen subdirectories), and the same candidate rows as forecast.
The historical teacher itself is never opened. Transfer/storage quantities below
are file-content bytes. Operating-system or hardware IO needs separate telemetry.
"""
import hashlib
import json
import math
from pathlib import Path
import time

from forecast import AUDIT, HERE, PINS, WIDTHS, checked_json, digest, registered, require

RAW_INDEX_SHA = "31785ffd4836db6a985791315c225f408310f819a3b50111c9e9226f93d87b20"
PUBLISHED_MATCHED = {"gpt2": "c633f66f5f274521bd9f234de8a359f9e0b35c4780855440518d3333649b7ab0",
                     "qwen": "b56dc4b0a5b74a6c69ea29da6736d1ecb3147b2280803f62b02500468f97c6bf"}


def elapsed(value):
    require(type(value) in (float, int) and math.isfinite(value) and value >= 0, "Invalid measured duration")
    return value


def physical(path, expected):
    require(path.stat().st_size == expected["bytes"] and digest(path) == expected["sha256"],
            f"Archive size or digest differs: {path.name}")
    return dict(bytes=expected["bytes"], sha256=expected["sha256"])


def prefix_receipt(path, native, expect):
    acc = hashlib.sha256()
    paid = {}
    with path.open("rb") as f:
        for b in WIDTHS:
            key = str(b)
            entry = native["prefix"][key]
            left = entry["bytes"] - f.tell()
            require(left > 0, "Non-increasing registered native prefix")
            while left:
                data = f.read(min(left, 4 << 20))
                require(data, "Short native prefix")
                acc.update(data)
                left -= len(data)
            require(acc.hexdigest() == entry["sha256"], "Purchased prefix digest differs")
            paid[key] = dict(bytes=f.tell(), sha256=acc.hexdigest())
        for data in iter(lambda: f.read(4 << 20), b""):
            acc.update(data)
        require(f.tell() == expect["bytes"] and acc.hexdigest() == expect["sha256"], "Full prefix file differs")
    return dict(bytes=expect["bytes"], sha256=expect["sha256"], paid_prefixes=paid,
                unpurchased_trailing_bytes=expect["bytes"]-paid["16"]["bytes"])


def candidate_bill(candidates):
    result = {}
    files = {}
    for name, row in candidates.items():
        costs = row["capture_costs"]
        path = Path(row["capture_path"])
        cap = checked_json(path, row["capture_sha256"])
        if "status" in cap:
            require(cap["event_key"] == name and cap["file_sha256"] == row["file_sha256"] and
                    cap["file_bytes"] == row["file_bytes"] and cap["status"] == row["status"]
                    and cap.get("costs") == costs, "Candidate accounting differs from the sealed event")
        else:
            require(path.name == "complete.json" and row["status"] == "complete", "Unrecognized historical receipt")
            pre = checked_json(path.with_name("preflight.json"), cap["preflight"])
            require(pre["file_sha256"] == row["file_sha256"] and costs["native_capture_seconds"] == cap["seconds"]
                    and costs["external_acquisition"] is None, "Historical capture accounting differs")
        sha = row["file_sha256"]
        require(files.setdefault(sha, row["file_bytes"]) == row["file_bytes"], "Conflicting candidate size")
        complete = row["status"] == "complete"
        docs = cap.get("documents", [])
        result[name] = dict(file_sha256=sha, file_bytes=row["file_bytes"], capture_sha256=row["capture_sha256"],
                            status=row["status"], complete_candidate_logit_file_bytes=
                            sum(d["bytes"] for d in docs) if complete else None, capture_costs=costs)
    return dict(by_event=result, distinct_model_artifact_bytes=sum(files.values()),
                acquisition_and_capture_shared_by_all_actions=True, physical_disk_io_bytes=None)


def family_bill(family, historical, matched, candidates):
    tick = time.perf_counter()
    historical, matched = Path(historical), Path(matched)/family
    index = checked_json(AUDIT/"chronological-release/raw-index.json", RAW_INDEX_SHA)["files"]
    budget = registered("budgets.json")
    plan = budget["families"][family]
    base = registered("baseline.json")["teacher_packets"]
    producer = checked_json(historical/"producer.json", index["producer.json"]["sha256"])
    require((historical/"producer.json").stat().st_size == index["producer.json"]["bytes"], "Producer size differs")
    writer = producer["families"][family]
    scope = writer["scopes"]["all"]
    escrow = index[f"escrow/{family}.npy"]
    require(escrow["sha256"] == writer["escrow_sha256"] == plan["teacher_sha256"] and
            escrow["bytes"] == writer["escrow_bytes"], "Writer, teacher registration and raw index differ")
    root = f"packets/{family}/all/"
    folder = historical/root
    entries = {name: index[root+name] for name in ("manifest.json", "meta.json", "prefix.bin", "native.bin", "qeval.bin")}
    require(all(base[root+k] == e["sha256"] for k, e in entries.items()), "Registration and historical raw index differ")
    native = checked_json(folder/"manifest.json", scope["manifest_sha256"])
    require(scope["manifest_sha256"] == entries["manifest.json"]["sha256"] and
            native["meta"] == entries["meta.json"]["sha256"] and native["native_sha256"] == entries["native.bin"]["sha256"]
            and native["qeval_sha256"] == entries["qeval.bin"]["sha256"] == plan["qeval128_sha256"] and
            (native["n"], native["v"]) == (plan["n"], plan["v"]), "Producer scope differs from registration")
    files = {k: physical(folder/k, e) for k, e in entries.items() if k != "prefix.bin"}
    files["prefix.bin"] = prefix_receipt(folder/"prefix.bin", native, entries["prefix.bin"])
    require(files["native.bin"]["bytes"] == plan["full_code_bytes"] and files["qeval.bin"]["bytes"] ==
            plan["qeval128_bytes"], "Original point archives differ")
    source_receipt = HERE/"rehearsal"/(family+"-matched-manifest.json")
    original = checked_json(source_receipt, PUBLISHED_MATCHED[family])
    local_path = matched/"matched-manifest.json"
    local_raw = local_path.read_bytes()
    local_hash = hashlib.sha256(local_raw).hexdigest()
    actual = json.loads(local_raw)
    tiers = {}
    for material in (original, actual):
        require(material["family"] == family and material["budgets_sha256"] == PINS["budgets.json"] and
                material["teacher_sha256"] == plan["teacher_sha256"] and material["teacher_bytes"] == escrow["bytes"] and
                material["writer_source_sha256"] == budget["writer_source_sha256"] and
                set(material["packets"]) == {str(b) for b in WIDTHS}, "Matched archive provenance differs")
        elapsed(material["teacher_auth_seconds"])
    for bits in WIDTHS:
        k = str(bits)
        tier = plan["tiers"][k]
        cap = plan["qeval128_bytes"] + native["prefix"][k]["bytes"]
        require(cap == tier["cap_bytes"] and tier["k"] == min(plan["v"]-1, (cap//plan["n"]-4)//12) and
                tier["actual_bytes"] == plan["n"]*(12*tier["k"]+4), "Width or hard ceiling differs")
        expected = dict(file=f"matched-{k}.bin", bytes=tier["actual_bytes"], k=tier["k"], sha256=tier["sha256"])
        for material in (original, actual):
            packet = material["packets"][k]
            require(all(packet.get(n) == val for n, val in expected.items()), "Matched packet receipt differs")
            if packet["production_seconds"] is not None:
                elapsed(packet["production_seconds"])
        physical(matched/expected["file"], expected)
        tiers[k] = dict(expected, cap_bytes=cap, unused_capacity_bytes=cap-expected["bytes"],
                        original_production_seconds=original["packets"][k]["production_seconds"],
                        local_receipt_production_seconds=actual["packets"][k]["production_seconds"])
    total = sum(r["bytes"] for r in tiers.values())
    require(total == original["standalone_archive_bytes"] == actual["standalone_archive_bytes"],
            "Independent archive storage total differs")
    result = dict(family=family, budgets_sha256=PINS["budgets.json"], baseline_sha256=PINS["baseline.json"],
                  raw_index_sha256=RAW_INDEX_SHA, producer_sha256=index["producer.json"]["sha256"],
                  teacher_input=dict(escrow, evidence="Historical source and writer receipts; dense rows remain sealed"),
                  historical_packet_files=files, historical_packet_file_bytes=sum(v["bytes"] for v in files.values()),
                  source_read_and_verification_seconds_shared_across_both_families=
                  elapsed(producer["source_read_and_verification_seconds"]), native_writer=producer["writer"],
                  native_code_generation_seconds_once_per_family=elapsed(writer["cpp_seconds"]),
                  native_and_prefix_emission_seconds_all_scope=elapsed(scope["native_emit_seconds"]),
                  qeval128_emission_and_manifest_seconds_all_scope=elapsed(scope["qeval_emit_seconds"]),
                  matched=dict(original_manifest_sha256=PUBLISHED_MATCHED[family], local_manifest_sha256=local_hash,
                               local_matches_original_receipt=local_hash == PUBLISHED_MATCHED[family],
                               upstream_source_sha256=budget["writer_source_sha256"], standalone=tiers,
                               file_storage_bytes=total, local_manifest_file_bytes=len(local_raw),
                               original_teacher_authentication_seconds=original["teacher_auth_seconds"],
                               local_teacher_authentication_seconds=actual["teacher_auth_seconds"]),
                  candidates=candidate_bill(candidates),
                  end_to_end=dict(common_clock_wall_seconds=None, physical_disk_io_bytes=None,
                                 total_cost_advantage_established=False,
                                 interpretation="Writer, independent alternatives and reader have separate clocks. Metadata and candidate capture are shared. These component measurements support file charges and stage durations only."))
    result["accounting_verification_wall_seconds"] = time.perf_counter()-tick
    return result
