"""Freeze public object IDs and first appearances on their publisher's reachable main history."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import re
import time

import requests

HERE = Path(__file__).resolve().parent
HF = "https://huggingface.co"
Q = "Qwen3.5-0.8B"
FAMILIES = {
    "qwen": {
        "vultr": ("vultr/" + Q + "-GGUF", Q + "-Q4_K_M.gguf"),
        "ax": ("axteam/" + Q + "-GGUF", Q + "-Q4_K_M.gguf"),
        "bug": ("BugByte14/" + Q + "-Q4_K_M-GGUF", "qwen3.5-0.8b-q4_k_m.gguf"),
        "oldcard": ("oldcard-lab/" + Q + "-Kepler-GGUF", Q + "-Q4_K_M-from-Q8_0.gguf"),
        "andy": ("Andy5k/" + Q + "-hand-quant", Q + "-hq-mix.gguf"),
        "emee": ("emee-ai/" + Q + "-hand-quant", Q + "-hq-mix.gguf"),
        "kjarni": ("kjarni-ai/" + Q, Q + "-Q4_K_M.gguf"),
        "llamapal": ("LlamaPal/" + Q + "-Q4_K_M-GGUF", Q + "-Q4_K_M.gguf"),
        "athithya": ("Athithya117/" + Q + "-GGUF", Q + "-Q4_K_M.gguf"),
    },
    "gpt2": {
        "qf": ("QuantFactory/gpt2-GGUF", "gpt2.Q4_K_M.gguf"),
        "mr": ("mradermacher/gpt2-i1-GGUF", "gpt2.i1-Q4_K_M.gguf"),
        "mr-static": ("mradermacher/gpt2-GGUF", "gpt2.Q4_K_M.gguf"),
        "bat": ("batmac/gpt2-gguf", "ggml-model-Q4_K_M.gguf"),
        "al": ("Alcoft/gpt2-GGUF", "gpt2_Q4_K_M.gguf"),
    },
}
DATASETS = ["jyohukuchan/qwen3.5-0.8b-bf16-logits", "jyohukuchan/qwen38-flash-next-bf16-logits"]
GH = "https://raw.githubusercontent.com/onnx/models/"
ONNX_PATH = "text/machine_comprehension/gpt-2/model/gpt2-lm-head-10.tar.gz"
ONNX_REVS = ["d43d88886da3bf4aa77ba8c1774137179907fe17", "94abdef22a77c05f0be955aab2856e9166f7750d"]


def run(proxy):
    scratch = HERE.parents[2].parent / "chronological-release" / "discovery"
    scratch.mkdir(parents=True, exist_ok=True)
    def get(url):
        for attempt in range(7):
            try:
                response = requests.get(url, timeout=45, proxies={"https": proxy} if proxy else {})
                response.raise_for_status()
                return response
            except requests.RequestException:
                if attempt == 6:
                    raise
                time.sleep(1 + attempt)

    def json_at(url):
        cache = scratch / (hashlib.sha256(url.encode()).hexdigest() + ".json")
        if cache.exists():
            return json.loads(cache.read_bytes())
        obj = get(url).json()
        if "/revision/" in url:
            cache.write_text(json.dumps(obj),encoding="utf-8")
        return obj

    def item(job):
        family, alias, (repo, path) = job
        api = HF + "/api/models/" + repo
        page = get(api + "/commits/main")
        commits = page.json()
        while "next" in page.links:
            page = get(page.links["next"]["url"])
            commits += page.json()
        details = json_at(api + "/revision/" + commits[0]["id"] + "?blobs=true")
        blob = next(x for x in details["siblings"] if x["rfilename"] == path)
        timeline = list(reversed(commits))
        def present(index):
            rev = timeline[index]["id"]
            tree = json_at(api + "/revision/" + rev + "?blobs=true")["siblings"]
            return any(x["rfilename"] == path and x.get("lfs", {}).get("sha256") == blob["lfs"]["sha256"] for x in tree)
        # Check all earlier revisions, including deletion or replacement, rather
        # than infer first public appearance from the repository creation date.
        for i, c in enumerate(timeline):
            if present(i):
                break
        else:
            raise ValueError("Published file disappeared")
        return family, alias, dict(repo=repo, path=path, bytes=blob["size"], sha256=blob["lfs"]["sha256"],
            card_revision=details["sha"], base_model=details.get("cardData", {}).get("base_model"),
            first_commit=c["id"], utc=c["date"], earlier_revisions_checked=i,
            previous_commit=timeline[i-1]["id"] if i else None)

    jobs=[(f, a, pair) for f, files in FAMILIES.items() for a, pair in files.items()]
    out={"candidates": {f: {} for f in FAMILIES}, "public_datasets": {}, "onnx_archives": []}
    with ThreadPoolExecutor(7) as pool:
        for family, alias, spec in pool.map(item, jobs):
            out["candidates"][family][alias] = spec
    for repo in DATASETS:
        api = HF + "/api/datasets/" + repo
        commits = get(api + "/commits/main").json()
        assert len(commits) == 2
        old = get(api + "/revision/" + commits[1]["id"] + "?blobs=true").json()["siblings"]
        assert {r["rfilename"] for r in old} == {".gitattributes"}
        files = get(api + "/revision/" + commits[0]["id"] + "?blobs=true").json()["siblings"]
        dense = [r for r in files if r["rfilename"].endswith(".f32")]
        out["public_datasets"][repo]=dict(first_commit=commits[0]["id"],utc=commits[0]["date"],
            previous_commit=commits[1]["id"],n_float_files=len(dense),float_bytes=sum(z["size"] for z in dense),
            paths=[dict(path=z["rfilename"],sha256=z["lfs"]["sha256"],bytes=z["size"]) for z in dense])
    for revision in ONNX_REVS:
        c = get("https://api.github.com/repos/onnx/models/commits/" + revision).json()["commit"]
        pointer=get(GH + revision + "/" + ONNX_PATH).text
        oid, length = re.search(r"oid sha256:([a-f0-9]{64})\s+size (\d+)", pointer).groups()
        out["onnx_archives"].append(dict(revision=revision,utc=c["committer"]["date"],path=ONNX_PATH,
                                    sha256=oid,bytes=int(length)))
    p=HERE/"sources.json"
    p.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(hashlib.sha256(p.read_bytes()).hexdigest())


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--proxy")
    run(p.parse_args().proxy)
