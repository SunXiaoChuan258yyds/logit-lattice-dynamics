"""Fingerprint only the immutable objects listed before activation, one model at a time."""
import argparse
import importlib.util
from pathlib import Path
import tempfile

import identity
import watch
from publication import write_new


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


def run(out, scratch, dll, roots, proxy, workers, family=None):
    entries = catalogue()
    already = watch.read(watch.HERE / "known-identities.json")["by_file_sha256"]
    needed_sizes = {n for h, (f, n, _) in entries.items()
                    if h not in already and (family is None or family == f)}
    local = {}
    for root in roots:
        for p in root.glob("*.gguf"):
            if p.stat().st_size in needed_sizes:
                local[identity.file_sha(p)] = p
    scratch.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    fetch = fetch_module()
    missing = []
    for key, (fam, size, sources) in sorted(entries.items(), key=lambda e: (e[1][1], e[0])):
        if key in already or (family is not None and family != fam):
            continue
        dest = out / (key + ".json")
        if dest.exists():
            v = watch.read(dest)
            if (v["file_sha256"], v["bytes"], v["family"], v["decoder_dll_sha256"]) != (
                    key, size, fam, identity.file_sha(dll)):
                raise ValueError("Existing receipt differs from the immutable inventory")
            continue
        for repo, rev, filename in sources:
            with tempfile.TemporaryDirectory(dir=scratch, prefix="identity-") as tmp:
                work = Path(tmp)
                try:
                    source_file = local.get(key)
                    if source_file is None:
                        manifest = {"catalogs": [{"repo": repo, "revision": rev, "files": [
                            {"id": key, "role": "historical", "file": filename,
                             "bytes": size, "sha256": key}]}]}
                        write_new(work / "inputs.json", manifest)
                        fetch.HERE = work
                        fetch.fetch(work, proxy, workers)
                        source_file = work / "weights" / (key + ".gguf")
                    result = identity.fingerprint(fam, source_file, key, dll)
                    result["historical_source"] = {"repo": repo, "revision": rev, "path": filename}
                    write_new(dest, result)
                    print(fam, key, result["status"], flush=True)
                    break
                except (OSError, RuntimeError, ValueError) as exc:
                    print("Attempt failed", fam, key, repo, type(exc).__name__, str(exc)[:210], flush=True)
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
    p.add_argument("--proxy")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    p.add_argument("--family", choices=watch.BASES)
    args = p.parse_args()
    run(args.out, args.scratch, args.ggml_base, args.local_weights,
        args.proxy, args.workers, args.family)
