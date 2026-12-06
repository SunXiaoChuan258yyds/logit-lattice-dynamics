"""Build a portable source ZIP and cloneable, self-contained history from a single commit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
CATALOG = "MANIFEST.sha256"
CHUNK = 2 ** 20


def git(directory, *args):
    return subprocess.check_output(["git", "-C", str(directory), *map(str, args)])


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(CHUNK), b""):
        h.update(block)
    return h.hexdigest()


def tree(repo, sha):
    paths = {}
    for line in git(repo, "ls-tree", "-rz", sha).split(b"\0"):
        if not line:
            continue
        meta, name = line.split(b"\t", 1)
        mode, kind, oid = meta.decode().split()
        if kind != "blob" or mode not in {"100644", "100755"}:
            raise ValueError(f"Unsupported tree entry {name!r}, mode {mode}")
        paths[name.decode("utf8")] = oid
    return paths


def bundle(repo, sha, temp):
    mirror = temp / "isolated.git"
    git(temp, "init", "--bare", "-q", mirror)
    refs = git(repo, "for-each-ref", "--merged", sha, "--format=%(refname)", "refs/heads", "refs/tags").decode().splitlines()
    # Scope each ref to the exact target or its ancestors. Do not export other branches.
    refspecs = []
    heads = []
    for ref in refs:
        oid = git(repo, "rev-parse", ref).decode().strip()
        refspecs.append(f"{oid}:{ref}")
        if ref.startswith("refs/heads/") and oid == sha:
            heads.append(ref)
    checkout = git(repo, "rev-parse", "--abbrev-ref", "HEAD").decode().strip()
    preferred = "refs/heads/" + checkout
    head = preferred if preferred in heads else (heads[0] if heads else "refs/heads/handoff-" + sha[:12])
    if not heads:
        refspecs.append(f"{sha}:{head}")
    git(mirror, "fetch", "--quiet", "--no-tags", repo, *refspecs)
    git(mirror, "symbolic-ref", "HEAD", head)
    path = temp / "history.bundle"
    git(mirror, "bundle", "create", path, "--branches", "--tags", "HEAD")
    return path, head, git(mirror, "show-ref").decode().splitlines()


def archive(repo, rev, output):
    sha = git(repo, "rev-parse", "--verify", "--end-of-options", rev + "^{commit}").decode().strip()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".paper-handoff-", dir=output.parent) as work:
        tmp = Path(work)
        hist, head, refs = bundle(repo, sha, tmp)
        source = tmp / "tree.zip"
        git(repo, "archive", "--format=zip", "-o", source, sha)
        blobs = tree(repo, sha)
        partial = tmp / "handoff.zip"
        hashes = {}
        with zipfile.ZipFile(source) as src, zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
            files = {i.filename for i in src.infolist() if not i.is_dir()}
            if files != set(blobs):
                raise ValueError("git archive omitted or added a tracked path")
            for name in sorted(files):
                data = src.read(name)
                blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                if blob != blobs[name]:
                    raise ValueError(f"Archived bytes differ from the Git blob for {name}")
                dest = "project/" + name
                # Preserve original mode and upstream archive flags.
                info = src.getinfo(name)
                info.filename = dest
                z.writestr(info, data)
                hashes[dest] = hashlib.sha256(data).hexdigest()
            z.write(hist, "history.bundle", compress_type=zipfile.ZIP_STORED)
            with hist.open("rb") as stream:
                hashes["history.bundle"] = digest(stream)
            meta = dict(commit=sha, default_ref=head, refs=refs, tracked_files=len(files),
                        commits=int(git(repo, "rev-list", "--count", sha)))
            extras = {"RELEASE.json": (json.dumps(meta, indent=2) + "\n").encode(),
                      "开始阅读.md": ("# 论文移交包\n\n英文论文 [project/paper/main.pdf](project/paper/main.pdf)　"
                                   "中文摘要 [project/paper/decision-zh.pdf](project/paper/decision-zh.pdf)\n\n"
                                   "研究材料、重跑与第三方输入见 [移交指南](project/docs/HANDOFF.md)。\n\n"
                                   "在本目录执行 `git clone history.bundle research` 即可离线恢复研究历史。\n\n"
                                   f"本次提交 `{sha}`。各成员的 SHA-256 列于 MANIFEST.sha256。\n").encode()}
            for name, data in extras.items():
                hashes[name] = hashlib.sha256(data).hexdigest()
                z.writestr(name, data)
            z.writestr(CATALOG, "".join(f"{value}  {name}\n" for name, value in sorted(hashes.items())))
        verify(partial, tmp / "verification")
        if output.exists():
            raise FileExistsError(output)
        os.rename(partial, output)
    return sha


def verify(path, temp):
    temp.mkdir()
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or z.testzip() is not None:
            raise ValueError("Duplicate member or ZIP CRC failure")
        rows = [line.split("  ", 1) for line in z.read(CATALOG).decode().splitlines()]
        expected = {name: value for value, name in rows}
        if len(expected) != len(rows) or set(expected) != set(names) - {CATALOG}:
            raise ValueError("Manifest and ZIP member sets differ")
        for name, value in expected.items():
            with z.open(name) as stream:
                if digest(stream) != value:
                    raise ValueError(f"SHA-256 mismatch: {name}")
        meta = json.loads(z.read("RELEASE.json"))
        hist = temp / "history.bundle"
        with hist.open("wb") as out, z.open("history.bundle") as stream:
            shutil.copyfileobj(stream, out)
        git(temp, "init", "-q", "empty")
        git(temp / "empty", "bundle", "verify", hist)
        clone = temp / "restored"
        git(temp, "clone", "-q", hist, clone)
        sha = git(clone, "rev-parse", "HEAD").decode().strip()
        if sha != meta["commit"] or git(clone, "symbolic-ref", "HEAD").decode().strip() != meta["default_ref"]:
            raise ValueError("Unexpected cloned revision or default branch")
        git(clone, "fsck", "--full", "--no-reflogs")
        refs = set(git(temp, "bundle", "list-heads", hist).decode().splitlines())
        if refs != set(meta["refs"]) | {sha + " HEAD"}:
            raise ValueError("Bundled refs differ from the release receipt")
        blobs = tree(clone, sha)
        if set(blobs) != {n[8:] for n in names if n.startswith("project/")}:
            raise ValueError("Cloned tree differs from ZIP member set")
        for name, oid in blobs.items():
            data = z.read("project/" + name)
            if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != oid:
                raise ValueError(f"Cloned Git object differs from ZIP bytes: {name}")
        if int(git(clone, "rev-list", "--count", sha)) != meta["commits"] or len(blobs) != meta["tracked_files"]:
            raise ValueError("Unexpected history or tree size")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="command", required=True)
    pack = mode.add_parser("build")
    pack.add_argument("--rev", default="HEAD")
    pack.add_argument("--out", type=Path, required=True)
    check = mode.add_parser("verify")
    check.add_argument("zip", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        print(archive(ROOT, args.rev, args.out.resolve()), args.out)
    else:
        with tempfile.TemporaryDirectory() as directory:
            print(json.dumps(verify(args.zip.resolve(), Path(directory) / "verification"), indent=2))
