"""Freeze the official QA title sample and its model catalog."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BASE = ROOT.parent
WORK = BASE / "publisher-qa"
FAMILIES = ("smol360", "lfm350")
PUBS = ("bartowski", "mradermacher", "quantfactory")
URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
DATA_SHA = "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"
TEMPLATE = "Read the passage and answer the question with a short phrase from the passage.\n\nPassage: {context}\n\nQuestion: {question}\nAnswer:"


def read(p):
    return json.loads(p.read_bytes())


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
        return h.hexdigest()


def save(path, obj):
    data = (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing file differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def freeze():
    source = WORK / "dev-v1.1.json"
    assert sha(source) == DATA_SHA
    doc = read(source)
    rows = []
    for article in doc["data"]:
        choices = [(qa, par["context"]) for par in article["paragraphs"] for qa in par["qas"]]
        qa, context = min(choices, key=lambda x: (hashlib.sha256(x[0]["id"].encode()).digest(), x[0]["id"]))
        assert all(context[a["answer_start"]:a["answer_start"] + len(a["text"])] == a["text"] for a in qa["answers"])
        rows.append(dict(title=article["title"], id=qa["id"], answers=qa["answers"], question=qa["question"],
                         context=context, population=len(choices), prompt=TEMPLATE.format(context=context, question=qa["question"])))
    assert len({r["title"] for r in rows}) == len(rows) == 48
    catalog = HERE.parent.parent / "publisher-transfer/inputs.json"
    weights = {f["id"]:dict(f, repo=c["repo"], revision=c["revision"]) for c in read(catalog)["catalogs"]
               for f in c["files"] if c["family"] in FAMILIES and f["role"] != "out-of-frame"}
    assert len(weights) == 8
    save(HERE/"inputs.json", dict(source=URL, source_sha256=DATA_SHA, catalog_sha256=sha(catalog), rows=rows, weights=weights))


if __name__ == "__main__":
    freeze()
