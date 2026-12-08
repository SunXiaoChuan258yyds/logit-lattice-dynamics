"""Freeze the preregistered public index queries. No native row is fetched here."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.parse import quote

import requests

HERE = Path(__file__).resolve().parent
CARDS = HERE.parent / "sources/eaddario"
RAW = HERE.parents[5] / "native-holdout-raw"
HUB = "https://huggingface.co"
SALT = "native-holdout-p7"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    data = (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"Existing record differs: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def query(url, proxy, allow=()):
    for attempt in range(5):
        try:
            r = requests.get(url, proxies={"https": proxy} if proxy else {}, timeout=(15, 55))
            if r.status_code not in allow:
                r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(attempt+1)


def index(proxy):
    def one(key):
        kind, term = key
        url = f"{HUB}/api/{kind}?search={term}&sort=downloads&direction=-1&limit=100&full=true"
        r = query(url, proxy)
        results = []
        for entry in r.json():
            paths = [x["rfilename"] for x in entry.get("siblings", [])]
            hints = [n for n in paths if re.search(r"(\.logits$|\.kld($|\.\d)|gguf|perplexity|kl-divergence|llama[.-]cpp)", n, re.I)]
            tags = [t for t in entry.get("tags", []) if re.search(r"gguf|perplexity|llama[.-]cpp|quantiz|kl-divergence", t, re.I)]
            results.append(dict(id=entry["id"], sha=entry.get("sha"), hints=hints, tags=tags))
        return f"{kind}/{term}", dict(url=url, count=len(results), entries=results)
    with ThreadPoolExecutor(4) as pool:
        out = dict(pool.map(one, [(k,t) for k in ("datasets","models") for t in ("kld","logits")]))
    save(HERE / "public-index.json", out)


def operator(proxy):
    repo = "AtomicChat/Qwen3.8-27B-GGUF-metrics"
    api = f"{HUB}/api/datasets/{repo}"
    dataset = query(api + "?blobs=true",proxy).json()
    rev = dataset["sha"]
    def txt(path):
        u=f"{HUB}/datasets/{repo}/raw/{rev}/{path}"
        r=query(u,proxy);return dict(url=u, sha256=sha(r.content), text=r.text)
    refs=query(api+"/refs",proxy).json()
    history=query(api+"/commits/main",proxy).json()
    historical={}
    for h in ("a26e8bd0e8325cb4b2469720ccb829b3ae4eb3a6","a9fca6eba00d8f4afb03afc47599195d89163bb9"):
        r=query(api+f"/revision/{h}?blobs=true",proxy,allow=(404,))
        historical[h]=dict(status=r.status_code, url=r.url)
    model=query(f"{HUB}/api/models/AtomicChat/Qwen3.8-27B-GGUF?blobs=true",proxy).json()
    data=dict(repo=repo,revision=rev, manifest=txt("kld/base-neutral.manifest.txt"),
        instructions=txt("kld/README.md"),card_url=f"{HUB}/datasets/{repo}/blob/{rev}/README.md",
        card_sha256=txt("README.md")["sha256"], refs=refs, history=[{k:x[k] for k in ("id","title","date")} for x in history],
        native_directory={x["rfilename"]:x["size"] for x in dataset["siblings"] if x["rfilename"].startswith("kld/")},
        public_measurements=[x["rfilename"] for x in dataset["siblings"] if "kld" in x["rfilename"].lower() and not x["rfilename"].startswith("kld/")],
        historical=historical,model_repo=model["id"],model_revision=model["sha"],model_native_paths=[
            x["rfilename"] for x in model["siblings"] if re.search(r"logits|kld",x["rfilename"],re.I)])
    save(HERE / "atomicchat.json",data)


def local_roster():
    files, cards, tables = [read(CARDS/k) for k in ("other-files.json","inventory.json","tables.json")]
    choices = []
    for repo, directory in files.items():
        for name, item in directory.items():
            if not name.lower().endswith(".logits"):
                continue
            card = cards[repo]
            key = f"{SALT}/roster/{repo}/{name}"
            choices.append(dict(repo=repo, file=name, size=item["size"], sha256=item["sha256"], hash_order=sha(key.encode()),
                revision=card["head"], card_url=card["card"]["display"], card_sha256=card["card"]["sha256"],
                class_on_card=tables[repo]["classification"], tables=len(tables[repo]["tables"]),
                url=f"{HUB}/{repo}/resolve/{card['head']}/{quote(name)}"))
    choices.sort(key=lambda x:x["hash_order"])
    # The four smallest hashes in the complete local file list belong to four different families.
    # None of the duplicate or split files nor the excluded Qwen 4B precedes those four.
    assert [x["repo"].split("/")[1] for x in choices[:4]] == [
        "Qwen3.5-9B-GGUF","granite-4.1-8b-GGUF","gemma-4-26B-A4B-it-GGUF","K2-Horizon-MoVA-36B-A4B-GGUF"]
    save(HERE/"eaddario-roster.json",dict(all_archive_files=choices,selected=[x["sha256"] for x in choices[:4]]))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("index","operator","roster"));ap.add_argument("--proxy")
    a=ap.parse_args()
    if a.stage=="roster": local_roster()
    else: {"index":index,"operator":operator}[a.stage](a.proxy)
