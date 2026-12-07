"""Score-blind census of public deployment files. Only ids, provenance, and file metadata."""
import argparse
import concurrent.futures
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import quote

import requests


HUB = "https://huggingface.co"
HERE = Path(__file__).resolve().parent
CHECKPOINTS = [
    "EleutherAI/pythia-160m",
    "ibm-granite/granite-4.0-350m",
    "ibm-granite/granite-4.0-h-350m",
]
TARGET = re.compile(r"(?:^|[._/ -])q4_k_m(?:[._/ -]|$)", re.I)
REFERENCE = re.compile(r"(?:^|[._/ -])(?:bf16|f16|fp16|f32|fp32)(?:[._/ -]|$)", re.I)


def fetch(url, params=None):
    session = requests.Session()
    if args.proxy:
        session.trust_env = False
        session.proxies = {"https": args.proxy}
    for trial in range(3):
        try:
            response = session.get(url, params=params, timeout=(10, 30))
            response.raise_for_status()
            return response
        except requests.RequestException:
            if trial == 2:
                raise


def pages(url, params):
    result = []
    while url:
        resp = fetch(url, params)
        result.extend(resp.json())
        url = resp.links.get("next", {}).get("url")
        params = None
    return result


def repo_name_matches(base, repo):
    org, stem = base.lower().split("/")
    name = repo.lower().split("/")[-1]
    prefixes = ["", org + ".", org + "_", org + "_-_"]
    suffixes = ["-gguf", "-i1-gguf", "-q4_k_m-gguf", "-gguf-q4_k_m"]
    return any(name == prefix + stem + suffix for prefix in prefixes for suffix in suffixes)


def details(repo):
    data = fetch(f"{HUB}/api/models/{repo}", [("expand", f) for f in ("sha", "tags", "gated", "private")]).json()
    tags = data.get("tags", [])
    return dict(revision=data["sha"], gated=data.get("gated", False), private=data.get("private", False),
                bases=[t.partition(":")[2] for t in tags if t.startswith("base_model:") and t.count(":") == 1],
                license=[t.partition(":")[2] for t in tags if t.startswith("license:")])


def card_provenance(repo, revision, base):
    # Numerics, tables, rankings and evaluation sections never leave this filter.
    # Match an explicit upstream URI in a provenance sentence only.
    url = f"{HUB}/{repo}/raw/{revision}/README.md"
    try:
        card = fetch(url).text
    except requests.HTTPError:
        return None
    target = re.compile(r"https://huggingface\.co/" + re.escape(base) + r"(?=[)\s/#?]|$)", re.I)
    for line in card.splitlines():
        if not re.search(r"(?:base model|original model|quantized version of|quantized from|quantization of|quantized model of|GGUF format from|GGUF version of|converted from)", line, re.I):
            continue
        if target.search(line):
            return url
    return None


def examine(item):
    base, repo = item
    info = details(repo)
    rev = info["revision"]
    files = pages(f"{HUB}/api/models/{repo}/tree/{rev}", {"recursive": "true", "limit": 1000})
    provenance = ""
    if base.lower() in (b.lower() for b in info["bases"]):
        provenance = "hub-base-model"
    elif not info["bases"]:
        provenance = card_provenance(repo, rev, base) or ""
    eligible = []
    refs = []
    omissions = []
    for f in files:
        path = f["path"]
        if not path.lower().endswith(".gguf"):
            continue
        if not TARGET.search(path) and not REFERENCE.search(path):
            continue
        why = ""
        if not provenance:
            why = "upstream provenance unverified or conflicting"
        elif info["private"] or info["gated"]:
            why = "gated or private"
        elif info["license"] and info["license"] != ["apache-2.0"]:
            why = "different or ambiguous derivative license"
        elif not f.get("lfs", {}).get("oid"):
            why = "immutable content SHA unavailable"
        elif ("-of-" in path or "/" in path or "mmproj" in path.lower()):
            why = "shard, nested file, or projector"
        elif re.search(r"(?:^|[-_.])(?:iq|ud|qat)(?:[-_.]|$)", path, re.I):
            why = "different advertised quantization target"
        elif f["size"] > 800_000_000:
            why = "file exceeds 800 MB bound"
        if why:
            omissions.append(dict(path=path, reason=why))
            continue
        asset = dict(base=base, repo=repo, revision=rev, filename=path, size=f["size"], sha256=f["lfs"]["oid"],
                     url=f"{HUB}/{repo}/resolve/{rev}/{quote(path)}", provenance=provenance,
                     license=info["license"] or ["upstream Apache-2.0; derivative unspecified"])
        (eligible if TARGET.search(path) else refs).append(asset)
    return dict(base=base, repo=repo, metadata=info, eligible=eligible, references=refs, exclusions=omissions)


def main():
    inventories = {}
    jobs = []
    for base in CHECKPOINTS:
        stem = base.split("/")[-1]
        matches = pages(f"{HUB}/api/models", {"search": stem, "filter": "gguf", "limit": 1000, "expand": "sha"})
        ids = sorted(x["id"] for x in matches)
        accepted = [repo for repo in ids if repo_name_matches(base, repo)]
        inventories[base] = dict(base_metadata=details(base), naming_frame=accepted,
                                 excluded_name=[repo for repo in ids if repo not in accepted])
        jobs.extend((base, r) for r in accepted)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(examine, jobs))
    out = dict(checkpoints=CHECKPOINTS, coverage=inventories, source_repositories=records)
    file = HERE / "inventory.json"
    file.write_text(json.dumps(out, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    for base in CHECKPOINTS:
        subset = [r for r in records if r["base"] == base]
        for r in subset:
            print(base, r["repo"], len(r["eligible"]), [(x["filename"],x["size"],x["sha256"][:8]) for x in r["eligible"]],
                  [(x["filename"],x["size"]) for x in r["references"]], r["exclusions"])
    print("inventory SHA256", hashlib.sha256(file.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--proxy")
    args = parser.parse_args()
    main()
