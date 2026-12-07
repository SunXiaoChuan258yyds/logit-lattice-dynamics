"""Fingerprint only the immutable objects listed before activation, one model at a time."""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path, PureWindowsPath
import shutil
import tempfile
import zipfile

import identity
import watch
from publication import write_new

DELIVERY = Path.home() / "Downloads" / "logit-cache-market-20261207"
ARCHIVE = "market-prospective-complete-a2fc7da75823"
MEMBERS_RECEIPT_SHA = "4b3682513e6f11644fcaa8dec008ab418ecffd7559624fc83425bd12061d6465"
ARCHIVE_RECEIPT_SHA = "4e3f04a2791574f0f4314020f940cf15be900abe3935aea6c444bae590ef4060"


def catalogue():
    frozen = watch.read(watch.HERE / "baseline.json")
    result = {}
    for family, data in frozen["families"].items():
        for repo, row in sorted(data["repos"].items()):
            for f in row["files"]:
                key = f["sha256"]
                if key:
                    result.setdefault(key, (family, f["bytes"], []))[2].append(
                        (repo, row["head"], f["path"]))
    extra = watch.read(watch.HERE.parents[2] / "experiments/market_sources.json")["models"]
    widths = {values[4]: values[3] for values in extra.values()}
    previous = watch.read(watch.OLD / "sources.json")["candidates"]
    for group in previous.values():
        widths.update({x["sha256"]: x["bytes"] for x in group.values()})
    for key, x in frozen["earlier_known_file_objects"].items():
        row = result.setdefault(key, (x["family"], widths[key], []))
        if row[0] != x["family"]:
            raise ValueError("Inconsistent historical family")
        source = (x["source"], x["revision"], x["path"])
        if source not in row[2]:
            row[2].append(source)
    return result


def fetch_module():
    script = watch.HERE.parent / "external-tasks/fetch.py"
    spec = importlib.util.spec_from_file_location("archived_range_fetch", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def verified_json(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Historical delivery index SHA-256 differs: " + path.name)
    return json.loads(raw)


def delivery_index(delivery):
    receipt = verified_json(delivery / "market-complete.verification.json", MEMBERS_RECEIPT_SHA)
    plan = verified_json(delivery / "market-complete.plan.json", receipt["plan_sha256"])
    members = {r["name"]: r for r in receipt["members"]}
    indexed = {}
    for row in plan["additions"]:
        if not row["name"].lower().endswith(".gguf"):
            continue
        member = members[row["name"]]
        if (row["sha256"], row["size"]) != (member["sha256"], member["bytes"]):
            raise ValueError("Plan and member receipt disagree: " + row["name"])
        # The archived plan records the old absolute path. Resolve its basename in this delivery.
        local = delivery / "gguf" / PureWindowsPath(row["source"]).name
        indexed[row["sha256"]] = (local, member)
    return indexed


def extract_member(delivery, member, dest):
    proof = verified_json(delivery / (ARCHIVE + ".verification.json"), ARCHIVE_RECEIPT_SHA)
    archive = delivery / (ARCHIVE + ".zip")
    if archive.stat().st_size != proof["identity"]["joined_bytes"]:
        raise ValueError("Historical archive size differs from the sealed receipt")
    with zipfile.ZipFile(archive) as z:
        matches = [i for i in z.infolist() if i.filename == member["name"]]
        if len(matches) != 1:
            raise ValueError("Expected one archived member: " + member["name"])
        info = matches[0]
        if (info.file_size, info.CRC) != (member["bytes"], int(member["crc32"], 16)):
            raise ValueError("Archived member CRC or length differs")
        # ZipExtFile checks the payload CRC at EOF. fingerprint checks its registered SHA-256.
        with z.open(info) as source, dest.open("xb") as output:
            shutil.copyfileobj(source, output, 1 << 20)


def run(out, scratch, dll, roots, proxy, workers, family=None, delivery=DELIVERY):
    entries = catalogue()
    already = watch.read(watch.HERE / "known-identities.json")["by_file_sha256"]
    out.mkdir(parents=True, exist_ok=True)
    pending = {}
    dll_sha = None
    for key, (fam, size, sources) in sorted(entries.items(), key=lambda e: (e[1][1], e[0])):
        if key in already or (family is not None and family != fam):
            continue
        dest = out / (key + ".json")
        if dest.exists():
            v = watch.read(dest)
            if dll_sha is None:
                dll_sha = identity.file_sha(dll)
            if (v["file_sha256"], v["bytes"], v["family"], v["decoder_dll_sha256"]) != (
                    key, size, fam, dll_sha):
                raise ValueError("Existing receipt differs from the immutable inventory")
            continue
        pending[key] = (fam, size, sources)
    if not pending:
        return

    try:
        indexed = delivery_index(delivery)
    except (OSError, ValueError) as exc:
        print("Historical delivery index unavailable:", exc, flush=True)
        indexed = {}
    by_path = {p.resolve(): key for key, (p, _) in indexed.items()}
    sizes = {size for _, size, _ in pending.values()}
    local = defaultdict(list)
    for root in dict.fromkeys(p.resolve() for p in [delivery / "gguf", *roots]):
        for p in sorted(root.glob("*.gguf")):
            if p.is_file() and p.stat().st_size in sizes:
                key = by_path.get(p.resolve()) or identity.file_sha(p)
                if key in pending and p.stat().st_size == pending[key][1]:
                    local[key].append(p)

    scratch.mkdir(parents=True, exist_ok=True)
    fetch = None
    missing = []
    for key, (fam, size, sources) in pending.items():
        attempts = [("local", path, sources[0]) for path in local[key]]
        if key in indexed and indexed[key][1]["bytes"] == size:
            attempts.append(("archive", None, sources[0]))
        attempts.extend(("remote", None, source) for source in sources)
        for route, source_file, (repo, rev, filename) in attempts:
            with tempfile.TemporaryDirectory(dir=scratch, prefix="identity-") as tmp:
                work = Path(tmp)
                try:
                    if route == "archive":
                        source_file = work / (key + ".gguf")
                        extract_member(delivery, indexed[key][1], source_file)
                    elif route == "remote":
                        if fetch is None:
                            fetch = fetch_module()
                        manifest = {"catalogs": [{"repo": repo, "revision": rev, "files": [
                            {"id": key, "role": "historical", "file": filename,
                             "bytes": size, "sha256": key}]}]}
                        write_new(work / "inputs.json", manifest)
                        fetch.HERE = work
                        fetch.fetch(work, proxy, workers)
                        source_file = work / "weights" / (key + ".gguf")
                    result = identity.fingerprint(fam, source_file, key, dll)
                    result["historical_source"] = {"repo": repo, "revision": rev, "path": filename}
                except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
                    print("Attempt failed", fam, key, route, repo, type(exc).__name__, str(exc)[:210], flush=True)
                    continue
                write_new(out / (key + ".json"), result)
                print(fam, key, result["status"], route, flush=True)
                break
        else:
            missing.append(key)
    if missing:
        raise RuntimeError("Unresolved historical objects: " + ", ".join(missing))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--ggml-base", type=Path, required=True)
    p.add_argument("--local-weights", type=Path, nargs="*", default=[])
    p.add_argument("--delivery-dir", type=Path, default=DELIVERY,
                   help="Historical delivery directory containing gguf/, the sealed ZIP and receipts")
    p.add_argument("--proxy")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    p.add_argument("--family", choices=watch.BASES)
    args = p.parse_args()
    run(args.out, args.scratch, args.ggml_base, args.local_weights,
        args.proxy, args.workers, args.family, args.delivery_dir)
