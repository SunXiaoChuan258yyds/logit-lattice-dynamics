"""Resolve a public, immutable study record before opening held-out measurements."""
import base64
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile

import watch


def check_commit(value):
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("Use a full immutable Git commit")
    return value


def require_ancestor(older, newer):
    """The public commits must also be present in the checkout running this study."""
    check_commit(older)
    check_commit(newer)
    if older == newer:
        raise ValueError("The roster and forecast need successive publication stages")
    result = subprocess.run(
        ["git", "-C", str(watch.HERE), "merge-base", "--is-ancestor", older, newer],
        capture_output=True,
    )
    if result.returncode:
        raise ValueError("Missing commits or incompatible publication history")


def published_json(commit, filename, proxy=None):
    check_commit(commit)
    rel = PurePosixPath(filename)
    if (rel.is_absolute() or str(rel) != filename or ".." in rel.parts
            or not re.fullmatch(r"[A-Za-z0-9._/-]+\.json", filename)):
        raise ValueError("Use a JSON path relative to the registered study directory")
    path = watch.STUDY + "/" + filename
    response = watch.get(f"{watch.GITHUB}/contents/{path}", proxy, {"ref": commit})
    info = response.json()
    if info.get("type") != "file" or info.get("path") != path:
        raise ValueError("The requested record is not a public file at this path")
    if info.get("encoding") == "base64":
        raw = base64.b64decode("".join(info["content"].split()), validate=True)
    else:
        raw = subprocess.check_output(
            ["git", "-C", str(watch.HERE), "cat-file", "blob", commit + ":" + path]
        )
    if len(raw) != info["size"] or watch.gitblob(raw) != info["sha"]:
        raise ValueError("Public blob, length and local bytes disagree")
    return json.loads(raw), {
        "commit": commit, "path": path, "blob_sha": info["sha"],
        "sha256": hashlib.sha256(raw).hexdigest(),
        "server_utc": watch.stamp(parsedate_to_datetime(response.headers["Date"])),
    }


def write_new(path, data):
    """Publish only a complete JSON file; never replace an existing observation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False,
                       allow_nan=False) + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temp.unlink()
            raise
    try:
        os.link(temp, path)
    finally:
        temp.unlink()
    return hashlib.sha256(body).hexdigest()
