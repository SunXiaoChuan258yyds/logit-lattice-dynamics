"""Fetch only the 168 preregistered teacher rows from the pinned Qwen3.5 dataset."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import threading
import time

import numpy as np
import requests


REV = "fd1fcf483ca42de8b25124f8283b7d46cc9d6d1e"
TEACHER = "2fc06364715b967f1860aea9cf38778875588b17"
MANIFEST_SHA = "e1b5a8951386eab531294c9660f5e7b35fd621defd66fcacfbc1a0ce5aff0911"
BASE = "https://huggingface.co/datasets/jyohukuchan/qwen3.5-0.8b-bf16-logits/resolve/" + REV + "/"
WIDTH = 248320
VALID = 248070
CASE_FILES = ("reference/manifest.json", "corpus/all-cases.json", "corpus/wiki2-scored-inputs.json", "vocab.json")
LOCAL = threading.local()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    temp.write_bytes(data)
    temp.replace(path)


def save_json(path, obj):
    save(path, (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode())


def session(proxy):
    if not hasattr(LOCAL, "session"):
        s = requests.Session()
        if proxy:
            s.trust_env = False
            s.proxies.update({"http": proxy, "https": proxy})
        s.headers.update({"Accept-Encoding": "identity", "User-Agent": "teacher-row-reproduction/1.0"})
        LOCAL.session = s
    return LOCAL.session


def metadata(folder, proxy, offline=False):
    def checked(name, expected, expected_size=None):
        path = folder / "metadata" / name
        if path.exists():
            data = path.read_bytes()
        else:
            if offline:
                raise FileNotFoundError(f"missing local metadata: {path}")
            with session(proxy).get(BASE + name, timeout=(20, 60), stream=True) as response:
                response.raise_for_status()
                data = response.raw.read((expected_size or 100_000) + 1)
        if digest(data) != expected or (expected_size is not None and len(data) != expected_size):
            raise ValueError(f"metadata content mismatch: {name}")
        if not path.exists():
            save(path, data)
        return json.loads(data)

    top = checked("manifest.json", MANIFEST_SHA)
    files = {x["path"]: x for x in top["files"]}
    meta = {n: checked(n, files[n]["sha256"], files[n]["bytes"]) for n in CASE_FILES}
    reference = meta["reference/manifest.json"]
    if (top["teacher_revision"] != TEACHER or reference["revision"] != TEACHER
            or top["vocab_size"] != WIDTH or top["valid_token_ids"] != VALID
            or meta["vocab.json"]["valid_token_ids"] != list(range(VALID))):
        raise ValueError("unexpected vocabulary or teacher")
    cases = {c["id"]: c["token_ids"] for c in meta["corpus/all-cases.json"]["cases"]}
    wiki = {c["id"]: c["token_ids"] for c in meta["corpus/wiki2-scored-inputs.json"]["cases"]}
    refs = reference["cases"]
    if (len(refs) != 21 or len(cases) != 21 or {r["id"] for r in refs} != set(cases)
            or set(wiki) != {f"wiki2_r{i}" for i in range(10)}):
        raise ValueError("unexpected case inventory")
    specs = []
    for ref in refs:
        name = ref["id"]
        tokens = cases[name]
        count = len(tokens)
        if not re.fullmatch(r"[a-zA-Z0-9_]+", name):
            raise ValueError(f"invalid case ID: {name}")
        token_sha = digest(json.dumps(tokens, separators=(",", ":")).encode())
        filename = f"reference/{name}.f32"
        info = files[filename]
        if (ref["input_token_ids_sha256"] != "sha256:" + token_sha
                or ref["shape"] != [count, WIDTH] or ref["positions"] != list(range(count))
                or ref["logits_file"] != f"{name}.f32" or ref["nonfinite_count"] != 0
                or info["bytes"] != count * WIDTH * 4):
            raise ValueError(f"invalid matrix/positions/input digest: {name}")
        prefix = 55 if name in wiki else 0
        if prefix and (len(wiki[name]) != 2048 or tokens[prefix:] != wiki[name]):
            raise ValueError(f"scored input mismatch: {name}")
        size = count - prefix
        for s in range(8):
            lo = prefix + s * size // 8
            hi = prefix + (s + 1) * size // 8
            def key(i):
                return digest(f"market-v1|{name}|{i}".encode("ascii"))
            pos = min(range(lo, hi), key=key)
            start = pos * WIDTH * 4
            specs.append(dict(case=name, stratum=s, first=lo, stop=hi, position=pos,
                              scored_offset=pos-prefix, token_id=tokens[pos], selection_sha256=key(pos),
                              source_path=filename, source_sha256=info["sha256"], source_bytes=info["bytes"],
                              start=start, end=start + WIDTH * 4 - 1,
                              npy=f"teacher/{name}/s{s}-p{pos}.npy"))
    if sum(map(len,cases.values())) != top["positions"] or len(specs) != 168:
        raise ValueError("unexpected number of input positions or sample rows")
    return specs


def local_record(path, receipt, spec):
    record = json.loads(receipt.read_bytes())
    expected_range = f"bytes {spec['start']}-{spec['end']}/{spec['source_bytes']}"
    if (record["spec"] != spec or record["revision"] != REV or record["content_range"] != expected_range
            or record["upstream_commit"] != REV or record["linked_sha256"] != spec["source_sha256"]
            or record["linked_bytes"] != spec["source_bytes"]
            or record["status"] != 206 or record["npy_sha256"] != digest(path.read_bytes())):
        raise ValueError(f"saved row or receipt mismatch: {path}")
    row = np.load(path, allow_pickle=False)
    if (row.shape != (WIDTH,) or row.dtype.str != "<f4" or digest(row.tobytes()) != record["range_sha256"]):
        raise ValueError(f"saved float32 values differ from received bytes: {path}")
    return record


def obtain(folder, spec, proxy, offline):
    path = folder / spec["npy"]
    receipt = path.with_suffix(".json")
    if path.is_file() and receipt.is_file():
        return local_record(path, receipt, spec)
    if offline:
        raise FileNotFoundError(f"missing local row or receipt: {path}")
    start, end, total = spec["start"], spec["end"], spec["source_bytes"]
    url = BASE + spec["source_path"] + f"?download=true&range={start}-{end}"
    expected = f"bytes {start}-{end}/{total}"
    for attempt in range(5):
        try:
            with session(proxy).get(url, headers={"Range": f"bytes={start}-{end}"},
                                    stream=True, timeout=(20, 75)) as r:
                upstream = next((p for p in [*r.history, r] if p.headers.get("X-Repo-Commit")), None)
                if (upstream is None or upstream.headers["X-Repo-Commit"] != REV
                        or upstream.headers.get("X-Linked-ETag", "").strip('"') != spec["source_sha256"]
                        or upstream.headers.get("X-Linked-Size") != str(total)
                        or any(not p.url.startswith("https://") for p in [*r.history, r])):
                    raise OSError(f"pinned upstream length/hash/commit missing or wrong: {spec['source_path']}")
                if r.status_code != 206 or r.headers.get("Content-Range") != expected:
                    raise OSError(f"expected {expected}, received HTTP {r.status_code}, {r.headers.get('Content-Range')}")
                if r.headers.get("Content-Encoding", "identity").lower() != "identity":
                    raise OSError("unexpected Content-Encoding")
                raw = r.raw.read(WIDTH * 4 + 1)
                if len(raw) != WIDTH * 4:
                    raise OSError("short/long HTTPS range")
            break
        except (requests.RequestException, OSError) as exc:
            if attempt == 4:
                raise RuntimeError(f"could not retrieve {spec['source_path']} bytes {start}-{end}: {type(exc).__name__} {str(exc).split('?')[0]}") from None
            time.sleep(min(2 ** attempt, 8))
    row = np.frombuffer(raw, dtype="<f4")
    if not np.isfinite(row).all():
        raise ValueError(f"non-finite teacher output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    with temp.open("wb") as out:
        np.save(out, row, allow_pickle=False)
    temp.replace(path)
    record = dict(spec=spec, revision=REV, status=206, content_range=expected,
                  upstream_commit=REV, linked_sha256=spec["source_sha256"], linked_bytes=total,
                  range_sha256=digest(raw), npy_sha256=digest(path.read_bytes()))
    save_json(receipt, record)
    return local_record(path, receipt, spec)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=Path("build/q35-market"))
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--proxy", help="optional HTTPS request proxy URL")
    cli.add_argument("--plan-only", action="store_true")
    cli.add_argument("--verify-local", action="store_true")
    args = cli.parse_args()
    specs = metadata(args.output, args.proxy, args.verify_local)
    plan = dict(revision=REV, manifest_sha256=MANIFEST_SHA, teacher_revision=TEACHER,
                width=WIDTH, valid_token_count=VALID, numpy_dtype="<f4", rows=specs)
    save_json(args.output / "selection.json", plan)
    if args.plan_only:
        return
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(obtain, args.output, s, args.proxy, args.verify_local) for s in specs]
        completed = []
        for f in as_completed(pending):
            completed.append(f.result())
            if len(completed) % 16 == 0:
                print(f"Verified {len(completed)}/168 rows", flush=True)
    order = {(s["case"], s["stratum"]): i for i,s in enumerate(specs)}
    completed.sort(key=lambda r: order[r["spec"]["case"], r["spec"]["stratum"]])
    save_json(args.output / "teacher-receipt.json", dict(selection_sha256=digest((args.output/"selection.json").read_bytes()),
                                                       rows=len(completed), raw_bytes=len(completed)*WIDTH*4,
                                                       receipts=completed))
    print(f"Verified all {len(completed)} teacher ranges", flush=True)


if __name__ == "__main__":
    main()
