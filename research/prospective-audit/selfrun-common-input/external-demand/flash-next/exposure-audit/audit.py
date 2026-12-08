"""Join pinned historical outcomes to the forty Flash rows, including candidate identity."""

import argparse
import csv
import hashlib
import io
import json
import struct
import subprocess
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = next(a for a in HERE.parents if (a / ".git").exists())
FLASH = HERE.parent.relative_to(ROOT).as_posix()
BEFORE = "5b2893e01fe4a8d208edf887890996450df58930"
AFTER = "5656800a5c92a2ceb8b4fdf454242c68ec76a5eb"
ROLE = {"A": "B", "B": "A", "teacher": "teacher"}
HISTORY = [
    "results/reference-storage/source-verification.json", "results/reference-storage/rows.csv",
    "results/reference-storage/ranges.csv", "results/rank-public-transfer/rows.csv",
    "results/rank-public-transfer/publisher-check.json", "results/variable-rate-holdout-source/ranges.csv",
    "results/variable-rate-holdout-source/source-verification.json", "results/grouped-tail-holdout/rows.csv",
    "research/prospective-audit/chronological-release/rows.json", "results/transfer-packets-qwen/positions.json",
    "paper/decision-zh.tex", "paper/transfer-results.tex", "docs/REFERENCE_STORAGE_REPLAY.md",
    "docs/GROUPED_TAIL_HOLDOUT.md", "experiments/reference_stream.py",
]
OBSERVED = ["frame.json", "teacher-rows.json", "A-rows.json", "B-rows.json", "reveal.json", "scorer-transfer/scores.json"]
DIGEST = lambda data: hashlib.sha256(data).hexdigest()


def audit_sources():
    specs = [f"{BEFORE}:{p}" for p in HISTORY] + [f"{AFTER}:{FLASH}/{p}" for p in OBSERVED]
    process = subprocess.run(["git", "cat-file", "--batch"], cwd=ROOT, check=True,
                             input=("\n".join(specs) + "\n").encode(), stdout=subprocess.PIPE)
    stream = io.BytesIO(process.stdout)
    data, provenance = {}, []
    for spec, name in zip(specs, HISTORY + OBSERVED):
        oid, kind, size = stream.readline().split()
        assert kind == b"blob"
        payload = stream.read(int(size))
        assert stream.read(1) == b"\n"
        provenance.append({"git_spec": spec, "blob": oid.decode(), "sha256": DIGEST(payload)})
        if name.endswith(".csv"):
            data[name] = list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))
        elif name.endswith(".json"):
            data[name] = json.loads(payload)
    assert not stream.read()
    return data, provenance


def keys(rows):
    return {(int(r["case"]), int(r["position"])) for r in rows}


def panel(rows, selected):
    values = [float(rows[k]["dense_B"]) - float(rows[k]["dense_A"]) for k in sorted(selected)]
    return {"n": len(values), "dense_mean_turboderp_minus_xestrata": fmean(values) if values else None}


def write(name, obj):
    with (HERE / name).open("w", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


class HistoricalView:
    """A seekable original ZIP, without copying or inflating its retained prefix."""

    def __init__(self, stream, prefix, suffix):
        self.stream, self.prefix, self.suffix = stream, prefix, suffix
        self.pos, self.size = 0, prefix + len(suffix)

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        if self.pos < 0:
            raise OSError("Negative seek")
        return self.pos

    def read(self, n=-1):
        stop = min(self.size, self.pos+n) if n >= 0 else self.size
        if stop <= self.pos:
            return b""
        start, self.pos = self.pos, stop
        body = b""
        if start < self.prefix:
            self.stream.seek(start)
            body = self.stream.read(min(self.prefix, stop) - start)
        return body + self.suffix[max(0, start-self.prefix):max(0, stop-self.prefix)]


def check_zip(path, objects):
    with path.open("rb") as handle, ZipFile(path) as successor:
        recovery = json.loads(successor.read("previous-release/frozen-base-recovery.json"))
        directory = successor.read("previous-release/frozen-base-central-directory.bin")
        assert DIGEST(directory) == recovery["directory_sha256"]
        assert len(directory) == recovery["directory_bytes"]
        view = HistoricalView(handle, recovery["retained_prefix"], directory)
        assert view.size == recovery["old_bytes"]
        checked_path = "prospective/build-tools/checked-raw-payload.json"
        checked_data = successor.read(checked_path)
        checked_list = json.loads(checked_data)
        checked = {r["name"]: r for r in checked_list}
        with ZipFile(view) as legacy:
            sums = legacy.read("SHA256SUMS.txt")
            byname = {n: h for h, n in (l.split(None, 1) for l in sums.decode().splitlines() if l.strip())}
            entries = []
            for r in objects:
                name = "public-upstream/qwen38/" + r["path"]
                old, new = legacy.getinfo(name), successor.getinfo(name)
                fields = {"size": "file_size", "compressed": "compress_size", "offset": "header_offset", "crc": "CRC"}
                stats = {k: getattr(old, attr) for k, attr in fields.items()}
                assert stats == {k: getattr(new, attr) for k, attr in fields.items()}
                assert stats == {k: checked[name][k] for k in fields}
                assert stats["size"] == r["bytes"] and byname[name] == r["sha256"] == checked[name]["sha256"]
                entries.append({"name": name, "sha256": byname[name], **stats})
            return {"archive_basename": path.name, "recovery": recovery, "current_members": len(successor.namelist()),
                    "historical_members": len(legacy.namelist()), "historical_checksums": len(byname),
                    "historical_checksums_sha256": DIGEST(sums), "successor_historical_member_ledger": checked_path,
                    "successor_ledger_sha256": DIGEST(checked_data), "checked_ledger_records": len(checked_list),
                    "objects": entries, "object_bytes": sum(r["size"] for r in entries)}


def run(archive, reports):
    d, provenance = audit_sources()
    frame, reveal, newer = (d[n] for n in ("frame.json", "reveal.json", "scorer-transfer/scores.json"))
    verification, full, ranges, sample, published, hold_ranges, hold_source, grouped, chrono, packets = (d[n] for n in HISTORY[:10])
    full = {(int(r["case"]), int(r["position"])): r for r in full}
    population = set(full)
    assert population == {(c, i) for c in range(10) for i in range(2048)} and verification["dataset"] == frame["revision"]
    selected640 = keys([r for r in sample if r["vocab"] == "valid" and r["method"] == "dense_fp64"])
    assert selected640 == {(r["doc"], r["position"]) for r in packets}
    selected160 = keys(grouped)
    for source in ("teacher", "A", "B"):
        assert selected160 == {(int(r["case"]), int(r["first"])+i) for r in hold_ranges if r["source"] == source for i in range(8)}
    assert len(selected160) == hold_source["rows"] == 160 and len(selected640) == 640 and selected640.isdisjoint(selected160)
    assert len(ranges) == 1920
    range_map = {(int(r["case"]), int(r["first"]), r["source"]): r for r in ranges}
    assert len(range_map) == len(ranges)
    partial = {role: {(r["case"], r["scored_index"]): r for r in d[f"{role}-rows.json"]["rows"]} for role in ROLE}
    old_docs = {r["case"]: r for r in chrono["qwen"] if r["case"] in frame["docs"]}
    current, coordinates, objects, case_summary = set(), [], [], {}
    differences = {"dense": [], "official_dense": [], "native_vs_old_portable": [], "grouped512_vs_old_uniform512": []}
    rankings = {"native_vs_old_portable": 0, "grouped512_vs_old_uniform512": 0}
    physical_overlap = []
    for name, info in frame["docs"].items():
        c = int(name.split("_r")[-1])
        old_case = verification["cases"][c]
        assert old_case["case"] == c and old_case["rows"] == 2048
        for role, item in info["files"].items():
            assert item["sha256"] == old_case["sha256"][ROLE[role]]
            if role != "teacher":
                assert reveal["published_sources"][role]["sha256"] == published[ROLE[role]]["sha256"]
            objects.append({"doc": name, "role": role, "old_role": ROLE[role], **item})
        assert old_docs[name]["token_ids_sha256"] == info["files"]["teacher"]["input_sha256"].split(":")[1]
        dense_now = {r["position"]: r for r in reveal["docs"][name]["rows"]}
        scored_now = {r["position"]: r for r in newer["documents"][name]["rows"]}
        assert set(info["positions"]) == set(dense_now) == set(scored_now)
        for pos in info["positions"]:
            key = c, pos
            current.add(key)
            row, current_row = full[key], scored_now[pos]
            evidence = {}
            for role, item in info["files"].items():
                s = partial[role][name, pos]
                r = range_map[c, 32*(pos//32), ROLE[role]]
                assert r["object"] == item["path"] and int(r["start"]) <= s["bytes"][0] < s["bytes"][1] <= int(r["end"])
                assert s["physical_index"] == pos + item["row_offset"]
                evidence[role] = {"physical_index": s["physical_index"], "new_inclusive_range": s["bytes"],
                                  "payload_sha256": s["payload_sha256"], "old_32_row_range": [int(r["start"]), int(r["end"])],
                                  "old_range_sha256": r["sha256"]}
            if pos + info["files"]["teacher"]["row_offset"] in old_docs[name]["positions0"]:
                physical_overlap.append([c, pos])
            for role in ("A", "B"):
                old_role = ROLE[role]
                loss = current_row["loss"]
                for label, source_score, present_score in [
                    ("dense", float(row["dense_"+old_role]), loss["dense"][role]),
                    ("official_dense", dense_now[pos]["official_"+role], loss["dense"][role]),
                    ("native_vs_old_portable", float(row["llama_"+old_role]), loss["native"][role]),
                    ("grouped512_vs_old_uniform512", float(row["k512_"+old_role]), loss["radiance"][role])]:
                    differences[label].append((abs(source_score-present_score), struct.pack(">d", source_score)==struct.pack(">d", present_score)))
            for label, old_prefix, new_key in [("native_vs_old_portable", "llama_", "native"),
                                                ("grouped512_vs_old_uniform512", "k512_", "radiance")]:
                old_gap = float(row[old_prefix+"B"]) - float(row[old_prefix+"A"])
                new_gap = current_row["delta"][new_key]
                sign = lambda x: (x > 0) - (x < 0)
                rankings[label] += sign(old_gap) != sign(new_gap)
            coordinates.append({"doc": name, "scored_index": pos, "in_full_dense": True, "in_640": key in selected640,
                                "in_160": key in selected160, "in_public_reports_both": True,
                                "old_turboderp": float(row["dense_B"]), "old_xestrata": float(row["dense_A"]),
                                "new_dense": current_row["loss"]["dense"], "position_evidence": evidence})
        case_summary[name] = {"positions": sorted(info["positions"]), "overlap_full": len(info["positions"]),
                              "overlap_640": sorted(i for i in info["positions"] if (c,i) in selected640),
                              "overlap_160": sorted(i for i in info["positions"] if (c,i) in selected160)}
    assert len(current) == 40 and len(objects) == 30
    assert sum(r["bytes"] for r in objects) == verification["total_bytes"] == 62119731200
    assert all(flag for _,flag in differences["dense"])
    panels = {"old_full": population, "old_640": selected640, "old_160": selected160, "current_40": current,
              "current_after_removing_640_and_160": current - selected640 - selected160,
              "current_after_removing_previously_scored_positions": current - population}
    results = {"dataset_revision": frame["revision"], "signed_gap": "turboderp minus XeStrata",
               "panels": {k: panel(full, v) for k, v in panels.items()}, "cases": case_summary,
               "different_checkpoint_prior_qwen_same_input_physical_index_overlap": physical_overlap,
               "scores": {k: {"checked": len(v), "binary64_equal": sum(b for _,b in v), "max_abs_difference": max(a for a,_ in v)} for k,v in differences.items()},
               "different_row_winners": rankings, "past_full_publisher_max_error":
                   {role: max(c["max_publisher_error"][ROLE[role]] for c in verification["cases"]) for role in ("A","B")},
               "objects": objects, "coordinates": coordinates, "git_artifacts": provenance}
    write("exposure.json", results)
    if reports:
        public_rows = []
        tree = json.loads((HERE / "publisher-tree.json").read_bytes())["results"]
        for role, suffix in (("A", "td"), ("B", "xe")):
            filename = f"kl-wiki2-{suffix}.json"
            payload = (reports / filename).read_bytes()
            assert DIGEST(payload) == reveal["published_sources"][role]["sha256"]
            blob = hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()
            published_blob = next(r for r in tree if r["path"] == "results/" + filename)
            assert blob == published_blob["oid"] and len(payload) == published_blob["size"]
            errors = []
            for case in json.loads(payload)["cases"]:
                c = int(case["id"].split("_r")[-1])
                assert case["positions"] == list(range(2048)) and len(case["position_kld"]) == 2048
                errors.extend(abs(v - float(full[c,i]["dense_"+ROLE[role]])) for i,v in enumerate(case["position_kld"]))
            assert len(errors) == 20480 and max(errors) == results["past_full_publisher_max_error"][role]
            public_rows.append({"role": role, "filename": filename, "blob": blob, "sha256": DIGEST(payload),
                                "compared": len(errors), "exactly_equal": errors.count(0), "max_error": max(errors)})
        write("publisher-check.json", public_rows)
    if archive:
        write("zip-identity.json", check_zip(archive, objects))
    print(json.dumps({k:results[k] for k in ("panels","scores","different_row_winners")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Optional successor ZIP for read-only original directory verification")
    parser.add_argument("--reports", type=Path, help="Optional directory with original publisher JSON reports")
    args = parser.parse_args()
    run(args.archive, args.reports)
