"""Freeze public source names, immutable bytes, and public-domain text excerpts."""
import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
from pathlib import Path
import re
from types import SimpleNamespace
import zipfile

HERE = Path(__file__).resolve().parent
TRIAL = HERE.parent
STUDY = TRIAL.parent
ROOT = STUDY.parents[2]
WORK = ROOT.parent / "selfrun-service-trial"
RAW = WORK / "sources"
WEIGHTS = WORK / "weights"
CAPTURES = WORK / "captures"
MODEL_REPO = "bartowski/google_gemma-3-270m-it-GGUF"
MODEL_REV = "d127a4e2c6ed47fdf409a956867b604c040432f9"
CORPUS_REV = "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a"
BASE_URL = "https://huggingface.co/" + MODEL_REPO
INDEX_URL = f"https://huggingface.co/api/models/{MODEL_REPO}/revision/{MODEL_REV}?blobs=true"
CORPUS_URL = f"https://raw.githubusercontent.com/nltk/nltk_data/{CORPUS_REV}/packages/corpora/inaugural.zip"
YEARS = (1789,1793,1797,1801,1805,1809,1861,1865,1869,1873,1877,1881)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, obj):
    data = (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if path.read_bytes() != data:
            raise ValueError("Existing file differs: " + str(path))
    else:
        with path.open("xb") as out:
            out.write(data)


def read(path):
    return json.loads(path.read_bytes())


def fetch(proxy):
    import requests
    RAW.mkdir(parents=True, exist_ok=True)
    for label, url, wanted in (
        ("hub.json", INDEX_URL, None),
        ("model-card.md", f"{BASE_URL}/raw/{MODEL_REV}/README.md", "2cee6ab5d77ed2fea4e28fa86777054d47480defbc0b6d8f6d87434b0df9236a"),
        ("inaugural.zip", CORPUS_URL, "b3b2cb7bd82697b58ff79c75af20ab963810d191a8c3d1f7c240f98e5d27a895"),
    ):
        p = RAW / label
        if not p.is_file():
            r = requests.get(url, timeout=(15, 90), proxies={"https": proxy} if proxy else {})
            r.raise_for_status()
            p.write_bytes(r.content)
        if wanted and sha(p) != wanted:
            raise ValueError("Pinned source checksum mismatch: " + label)


def freeze():
    hub = read(RAW / "hub.json")
    assert hub["sha"] == MODEL_REV and hub["id"] == MODEL_REPO
    stem = "google_gemma-3-270m-it-"
    files = {s["rfilename"][len(stem):-5]: s for s in hub["siblings"]
             if s["rfilename"].startswith(stem) and s["rfilename"].endswith(".gguf")}
    fourbit = sorted(n for n in files if re.fullmatch(r"I?Q4_\w+", n))
    sizes = {files[n]["size"] for n in fourbit}
    names = sorted(set(fourbit) | {n for n in files if files[n]["size"] in sizes})
    aliases = {}
    for name in names:
        aliases.setdefault(files[name]["lfs"]["sha256"], []).append(name)
    chosen = {("Q4_K_M" if "Q4_K_M" in v else v[0]): v for v in aliases.values()}
    assert set(chosen) == {"Q4_0","Q4_1","Q4_K_M","Q4_K_S","IQ4_NL","IQ4_XS","Q3_K_M"}
    chosen["teacher"] = ["bf16"]
    objects = {}
    for alias, group in chosen.items():
        f = files["bf16" if alias == "teacher" else alias]
        objects[alias] = dict(repo=MODEL_REPO, revision=MODEL_REV, filename=f["rfilename"],
                              url=f"{BASE_URL}/resolve/{MODEL_REV}/" + f["rfilename"],
                              sha256=f["lfs"]["sha256"], size=f["size"], publisher_aliases=group)
    assert len({o["sha256"] for o in objects.values()}) == 8
    docs, excerpts = [], []
    with zipfile.ZipFile(RAW/"inaugural.zip") as z:
        for i, year in enumerate(YEARS):
            member, = [n for n in z.namelist() if re.fullmatch(f"inaugural/{year}-[^/]+.txt",n)]
            blob = z.read(member)
            try:
                encoding = "utf-8-sig"
                body = blob.decode(encoding)
            except UnicodeDecodeError:
                encoding = "latin1"
                body = blob.decode(encoding)
            excerpt = " ".join(body.split()[:64])
            assert len(excerpt.split()) == 64
            doc = f"doc{i+1:02d}"
            docs.append(dict(id=doc,text=excerpt))
            excerpts.append(dict(id=doc,year=year,panel=1+i//6,member=member,encoding=encoding,
                                 member_sha256=hashlib.sha256(blob).hexdigest(),
                                 text_sha256=hashlib.sha256(excerpt.encode()).hexdigest(),words=64))
    assert len({d["text"] for d in docs}) == len(YEARS)
    oldpaths = [STUDY/"documents.json", STUDY/"natural/panel1/documents.json",
                STUDY/"natural/panel2/documents.json", STUDY/"publisher-qa/inputs.json",
                ROOT.parent/"selfrun-common-input/heldout-layout/documents.json"]
    def strings(obj):
        if isinstance(obj, str):
            yield " ".join(obj.split())
        elif isinstance(obj, (dict,list)):
            for item in (obj.values() if isinstance(obj,dict) else obj):
                yield from strings(item)
    for path in oldpaths:
        for previous in strings(read(path)):
            assert all(d["text"] not in previous for d in docs), str(path)
    save(WORK/"documents.json",docs)
    save(HERE/"sources.json",dict(model_repository=MODEL_REPO,model_revision=MODEL_REV,
        upstream_model="google/gemma-3-270m-it",model_index=INDEX_URL,publisher_quantizer="llama.cpp b6139",
        model_card_url=f"{BASE_URL}/blob/{MODEL_REV}/README.md",model_card_sha256=sha(RAW/"model-card.md"),
        objects=objects,all_four_bit_aliases=fourbit,corpus_source=CORPUS_URL,
        corpus_sha256=sha(RAW/"inaugural.zip"),documents_sha256=sha(WORK/"documents.json"),
        corpus_members=excerpts,documents=docs,compared_input_files=[p.name if not p.is_relative_to(ROOT)
        else p.relative_to(ROOT).as_posix() for p in oldpaths]))


def acquire(proxy):
    # Reuse the project's range-and-full-digest verifier, placing all large weights outside Git.
    script = STUDY.parent/"assets/prepare_assets.py"
    spec = importlib.util.spec_from_file_location("trial_weight_downloader",script)
    download = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(download)
    download.HERE = WORK
    download.args = SimpleNamespace(proxy=proxy)
    objects = read(HERE/"sources.json")["objects"]
    def one(item):
        alias, obj = item
        dest = WEIGHTS/(alias+".gguf")
        if not dest.exists():
            download.acquire(obj)
            (WEIGHTS/(obj["sha256"]+".gguf")).rename(dest)
        if dest.stat().st_size != obj["size"] or sha(dest) != obj["sha256"]:
            raise ValueError("Downloaded object differs: " + alias)
        return alias
    WEIGHTS.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for name in pool.map(one,sorted(objects.items(),key=lambda item:item[0] != "teacher")):
            print("Verified",name,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sources","weights"])
    parser.add_argument("--proxy")
    args = parser.parse_args()
    if args.stage == "sources":
        fetch(args.proxy)
        freeze()
    else:
        acquire(args.proxy)
