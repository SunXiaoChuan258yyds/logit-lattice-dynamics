"""Freeze or recover source material without running either teacher or candidates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import zipfile

import requests

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[2]
RAW = ROOT.parent / "publisher-forecast-raw"
HUB = "https://huggingface.co"
CORPUS = "https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/inaugural.zip"
CORPUS_SHA = "b3b2cb7bd82697b58ff79c75af20ab963810d191a8c3d1f7c240f98e5d27a895"
MODELS = {
    "pythia": ("EleutherAI/pythia-70m-deduped", "tensorblock/pythia-70m-deduped-GGUF", ["Q2_K", "Q3_K_M"]),
    "smol": ("HuggingFaceTB/SmolLM2-135M", "QuantFactory/SmolLM2-135M-GGUF", ["Q4_K_S", "Q4_K_M"]),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, obj):
    data = (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing record differs: {path}")
    else:
        path.write_bytes(data)


def read(path):
    return json.loads(path.read_bytes())


def freeze(proxy):
    s = requests.Session()
    if proxy:
        s.proxies["https"] = proxy
    def get(url):
        res = s.get(url, timeout=(20, 60))
        res.raise_for_status()
        return res
    raw = RAW / "sources"
    raw.mkdir(exist_ok=True, parents=True)
    corpus = raw / "inaugural.zip"
    if not corpus.exists():
        corpus.write_bytes(get(CORPUS).content)
    assert digest(corpus) == CORPUS_SHA
    docs = []
    with zipfile.ZipFile(corpus) as arc:
        for year in range(1813, 1860, 4):
            member, = [n for n in arc.namelist() if n.startswith(f"inaugural/{year}-") and n.endswith(".txt")]
            data = arc.read(member)
            text = " ".join(data.decode("utf-8-sig").split()[:64])
            docs.append(dict(id=f"doc{len(docs)+1:02}", year=year, member=member, text=text,
                             member_sha256=hashlib.sha256(data).hexdigest()))
    out = {}
    for family, (up, second, formats) in MODELS.items():
        stem = up.split("/")[1]
        one = {}
        for prefix, repo, labels in [("teacher", f"mradermacher/{stem}-GGUF", ["f16"]),
                                     ("I", f"mradermacher/{stem}-i1-GGUF", formats), ("P", second, formats)]:
            meta = get(f"{HUB}/api/models/{repo}?blobs=true").json()
            rev = meta["sha"]
            card = get(f"{HUB}/{repo}/raw/{rev}/README.md").content
            assert up.lower() in card.decode().lower()
            (raw / (family+"-"+prefix+".md")).write_bytes(card)
            for idx, fmt in enumerate(labels):
                f, = [f for f in meta["siblings"] if f["rfilename"].lower().endswith(fmt.lower()+".gguf")]
                name = "teacher" if prefix == "teacher" else prefix+str(idx)
                one[name] = dict(repo=repo, revision=rev, filename=f["rfilename"], fmt=fmt,
                                 size=f["size"], sha256=f["lfs"]["sha256"], card_sha256=hashlib.sha256(card).hexdigest(),
                                 url=f"{HUB}/{repo}/resolve/{rev}/"+f["rfilename"])
        out[family] = dict(upstream=up, objects=one)
    save(HERE/"sources.json", dict(corpus_url=CORPUS, corpus_sha256=CORPUS_SHA, documents=docs, models=out))


def acquire(proxy):
    target = STUDY.parent/"assets/prepare_assets.py"
    spec = importlib.util.spec_from_file_location("range_acquire", target)
    dl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl)
    dl.HERE = RAW
    dl.args = SimpleNamespace(proxy=proxy)
    objects = [o for fam in read(HERE/"sources.json")["models"].values() for o in fam["objects"].values()]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(dl.acquire, objects))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze","acquire"])
    parser.add_argument("--proxy")
    args = parser.parse_args()
    {"freeze":freeze, "acquire":acquire}[args.stage](args.proxy)

