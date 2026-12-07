"""Freeze the complete upstream file menus and prior article IDs, without inference."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import unquote

import requests

HERE = Path(__file__).resolve().parent
CAP = 512*1024**2
REPO = "mradermacher/TinyLlama-1.1B-Chat-v1.0-i1-GGUF"
REV = "7e5548ff3cd9e52ff8f3963aa4cb3a882e5ff1c3"
REGISTRY = "https://registry.ollama.ai/v2/library/tinyllama"


def get(url, proxy):
    for attempt in range(3):
        try:
            r = requests.get(url, proxies={"https":proxy} if proxy else None, timeout=(10,35))
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 2:
                raise


def freeze(proxy):
    tags = get("https://ollama.com/library/tinyllama/tags",proxy).text
    listed = sorted({unquote(v).rsplit(":",1)[1] for v in re.findall(r'href="([^"?#]+)"',tags)
                     if unquote(v).startswith("/library/tinyllama:")})
    hf = get(f"https://huggingface.co/api/models/{REPO}/tree/{REV}?recursive=true&expand=true",proxy).json()
    rows = []
    for f in hf:
        if f["path"].endswith(".gguf"):
            fmt = f["path"].split(".i1-")[-1].removesuffix(".gguf")
            rows.append(dict(publisher=REPO,release=f["path"],format=fmt,bytes=f["size"],
                             id="imatrix-"+fmt.lower().replace("_","-"),sha256=f["lfs"]["oid"],
                             url=f"https://huggingface.co/{REPO}/resolve/{REV}/"+f["path"]))
    def manifest(tag):
        v = get(REGISTRY+"/manifests/"+tag,proxy)
        data = v.json()
        model, = [part for part in data["layers"] if part["mediaType"].endswith(".model")]
        sha = model["digest"].split(":")[1]
        fmt = tag.removeprefix("1.1b-chat-v1-").upper()
        return dict(publisher="ollama/library/tinyllama",release=tag,format=fmt,bytes=model["size"],
                    id="ollama-"+fmt.lower().replace("_","-"),sha256=sha,url=REGISTRY+"/blobs/sha256:"+sha,
                    registry_manifest_sha256=hashlib.sha256(v.content).hexdigest())
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows.extend(pool.map(manifest,[t for t in listed if t.startswith("1.1b-chat-v1-") or t=="latest"]))
    for x in rows:
        if x["release"]=="1.1b-chat-v1-fp16":
            x["role"]="reference"; x["id"]="teacher"
        elif x["release"]=="latest":
            x["role"]="default alias, exceeds cap"
        elif not re.match(r"^I?Q3(?:_|$)",x["format"],re.I):
            x["role"]="other nominal precision"
        elif x["bytes"]>CAP:
            x["role"]="exceeds cap"
        else:
            x["role"]="candidate"
    selected = [x for x in rows if x["role"] in ("candidate","reference")]
    assert len(selected)==7 and len({x["sha256"] for x in selected})==7
    art = HERE.parent/"transfer/articles.json"
    frame = json.loads(art.read_bytes())
    assert len(frame["articles"])==128
    documents = [{**{k:d[k] for k in ("id","title","text_sha256","source_url")},
                  "ordinal":i+17,"panel":i//12+1} for i,d in enumerate(frame["articles"][16:112])]
    assert len(documents)==len({d["id"] for d in documents})==96
    return dict(cap_bytes=CAP, full_ollama_tag_listing=listed, hf_revision=REV, catalog=rows,
                source_corpus_sha256=frame["source_sha256"],source_frame_sha256=hashlib.sha256(art.read_bytes()).hexdigest(),
                source_revision=frame["source_revision"],documents=documents)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proxy")
    args=parser.parse_args()
    data=(json.dumps(freeze(args.proxy),ensure_ascii=False,indent=2)+"\n").encode()
    dest=HERE/"inputs.json"
    if dest.exists() and dest.read_bytes()!=data:
        raise ValueError("Existing frozen inventory differs")
    dest.write_bytes(data)
