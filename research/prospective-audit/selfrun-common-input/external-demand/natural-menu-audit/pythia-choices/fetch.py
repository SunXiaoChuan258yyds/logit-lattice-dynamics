"""Collect pinned Open LLM Leaderboard files, validating every LFS digest."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent
REPO = "open-llm-leaderboard-old/details_EleutherAI__pythia-{}-deduped"
HOST = "https://huggingface.co"
TLS = threading.local()


def urls(model, revision):
    repo = REPO.format(model)
    return f"{HOST}/api/datasets/{repo}", f"{HOST}/datasets/{repo}/resolve/{revision}"


def get(url, proxy):
    import requests
    if not hasattr(TLS, "session"):
        TLS.session = requests.Session()
        if proxy:
            TLS.session.proxies.update({"https": proxy, "http": proxy})
    for attempt in range(6):
        try:
            response = TLS.session.get(url, timeout=(15, 45))
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def roster():
    return dict(re.findall(r"^\|([0-9.]+[mb])\|([a-f0-9]{40})\|$", (ROOT / "PROTOCOL.md").read_text(encoding="utf-8"), re.M))


def inventory(item, proxy):
    model, revision = item
    api, download = urls(model, revision)
    meta = get(f"{api}/revision/{revision}", proxy).json()
    assert meta["sha"] == revision
    folders = {d["rfilename"].split("/")[0] for d in meta["siblings"] if "|hendrycksTest-" in d["rfilename"] and d["rfilename"].startswith("2023-07-19")}
    assert len(folders) == 1
    entries = get(f"{api}/tree/{revision}/{quote(folders.pop(), safe='')}", proxy).json()
    output = []
    for f in entries:
        found = re.search(r"details_harness\|hendrycksTest-([a-z_]+)\|5_", f["path"])
        if found:
            output.append({"model": model, "subject": found[1], "bytes": f["size"], "sha256": f["lfs"]["oid"], "url": f"{download}/{quote(f['path'])}"})
    assert len(output) == len({v["subject"] for v in output}) == 57
    return output


def destination(entry):
    return ROOT / "raw" / entry["model"] / (entry["subject"] + ".parquet")


def fetch(entry, proxy):
    path = destination(entry)
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]:
        return
    payload = get(entry["url"], proxy).content
    if len(payload) != entry["bytes"] or hashlib.sha256(payload).hexdigest() != entry["sha256"]:
        raise ValueError(f"Unexpected payload for {entry['url']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_bytes(payload)
    os.replace(partial, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    index = ROOT / "inventory.json"
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        if not index.exists():
            models = roster()
            assert len(models) == 8
            groups = pool.map(lambda item: inventory(item, args.proxy), models.items())
            records = [entry for group in groups for entry in group]
            index.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        records = json.loads(index.read_text(encoding="utf-8"))
        assert len(records) == 456 and sum(r["bytes"] for r in records) < 500_000_000
        for i, _ in enumerate(pool.map(lambda f: fetch(f, args.proxy), records), 1):
            if i % 24 == 0:
                print(f"Verified {i}/{len(records)}", flush=True)


if __name__ == "__main__":
    main()
