"""Restore hash-pinned research inputs, build the research ZIP, or verify its contents."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen
import zipfile


ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "docs" / "RESEARCH_INPUTS.json"
MANIFEST = "MANIFEST.sha256"
CHUNK = 1024 * 1024


def sha(stream):
    h = hashlib.sha256()
    for b in iter(lambda: stream.read(CHUNK), b""):
        h.update(b)
    return h.hexdigest()


def check(path, expected):
    with path.open("rb") as f:
        if sha(f) != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")


def included(entries):
    return {x["path"]: x["sha256"] for x in entries if x["included"]}


def generated():
    evidence = json.loads((ROOT / "results/trajectory/manifest.json").read_bytes())
    sources = (json.dumps(evidence["sources"], indent=2) + "\n").encode()
    guide = (ROOT / "docs/HANDOFF.md").read_bytes()
    return {"RESEARCH_INPUTS.json": INDEX.read_bytes(), "使用说明.md": guide,
            "trajectory/sources.json": sources, "trajectory/expected-sources.json": sources}


def restore(root, rows, local_map):
    for entry in rows:
        dest = root / entry["path"]
        if dest.exists():
            check(dest, entry["sha256"])
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        # If a local map was supplied, stay offline and require a pinned local file.
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            partial = Path(f.name)
        try:
            if local_map is not None:
                with Path(local_map[entry["path"]]).open("rb") as src, partial.open("wb") as target:
                    shutil.copyfileobj(src, target, CHUNK)
            else:
                for url in entry["urls"]:
                    try:
                        with urlopen(Request(url, headers={"User-Agent": "Research-handoff/1.0"}), timeout=180) as src, partial.open("wb") as target:
                            shutil.copyfileobj(src, target, CHUNK)
                        check(partial, entry["sha256"])
                        break
                    except (ValueError, OSError) as error:
                        last_error = error
                else:
                    raise RuntimeError(f"No verified source for {entry['path']}") from last_error
            check(partial, entry["sha256"])
            os.replace(partial, dest)
        finally:
            partial.unlink(missing_ok=True)
    for name, data in generated().items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Different project-generated file already exists: {path}")
        path.write_bytes(data)


def verify(path, entries):
    expected = included(entries)
    for name, data in generated().items():
        expected[name] = hashlib.sha256(data).hexdigest()
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or set(names) != set(expected) | {MANIFEST}:
            raise ValueError("Unexpected, missing or duplicate research archive members")
        listed = [s.split("  ", 1) for s in z.read(MANIFEST).decode().splitlines()]
        actual = {name: value for value, name in listed}
        if len(listed) != len(actual) or set(actual) != set(names) - {MANIFEST}:
            raise ValueError("Manifest coverage differs from ZIP")
        for name, value in actual.items():
            with z.open(name) as f:
                # Reading to EOF checks the ZIP CRC and the digest in one pass.
                if sha(f) != value or value != expected[name]:
                    raise ValueError(f"Unexpected research archive digest: {name}")
    return len(actual)


def pack(root, out, entries):
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as d:
        partial = Path(d) / "research-inputs.zip"
        hashes = included(entries)
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
            for key in sorted(hashes):
                z.write(root / key, key)
            for name, data in generated().items():
                z.writestr(name, data)
                hashes[name] = hashlib.sha256(data).hexdigest()
            z.writestr(MANIFEST, "".join(f"{v}  {k}\n" for k, v in sorted(hashes.items())))
        verify(partial, entries)
        os.rename(partial, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    fetch = commands.add_parser("restore")
    fetch.add_argument("--root", type=Path, required=True)
    fetch.add_argument("--group", choices=("included", "external", "all"), default="included")
    fetch.add_argument("--local-map", type=Path, help="Private JSON mapping archive paths to authorized local files.")
    build = commands.add_parser("pack")
    build.add_argument("--root", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    validate = commands.add_parser("verify")
    validate.add_argument("zip", type=Path)
    args = parser.parse_args()
    entries = json.loads(INDEX.read_bytes())["files"]
    if args.action == "pack":
        pack(args.root, args.out.resolve(), entries)
        print(args.out)
    elif args.action == "restore":
        rows = [e for e in entries if args.group == "all" or e["included"] == (args.group == "included")]
        local = json.loads(args.local_map.read_bytes()) if args.local_map else None
        restore(args.root, rows, local)
        print(f"Verified {len(rows)} fixed inputs in {args.root}")
    else:
        print(f"Verified {verify(args.zip, entries)} files and all ZIP CRCs.")


if __name__ == "__main__":
    main()
