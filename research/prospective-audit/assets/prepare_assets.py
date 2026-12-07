"""Assemble the pre-inference family list and recover content-addressed public files."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import time
from pathlib import Path
from urllib.parse import quote

import requests

HERE = Path(__file__).resolve().parent
HUB = "https://huggingface.co"


def session():
    s = requests.Session()
    if args.proxy:
        s.trust_env = False
        s.proxies = {"https": args.proxy}
    return s


def tree(repo, rev):
    resp = session().get(f"{HUB}/api/models/{repo}/tree/{rev}", timeout=30)
    resp.raise_for_status()
    return resp.json()


def asset(base, repo, rev, item):
    return dict(base=base,repo=repo,revision=rev,filename=item["path"],size=item["size"],
                sha256=item["lfs"]["oid"],url=f"{HUB}/{repo}/resolve/{rev}/{quote(item['path'])}")


def freeze():
    doc = json.loads((HERE/"inventory.json").read_bytes())
    families = []
    for i, base in enumerate(doc["checkpoints"]):
        items = [i for i in doc["source_repositories"] if i["base"] == base]
        all_candidates = [a for item in items for a in item["eligible"]]
        all_refs = [a for item in items for a in item["references"]]
        base_rev = doc["coverage"][base]["base_metadata"]["revision"]
        source = asset(base,base,base_rev,next(f for f in tree(base,base_rev) if f["path"]=="model.safetensors"))
        if i == 1:
            mirror = "unsloth/granite-4.0-350m"
            mirror_rev = "b78a678c0e238ae002b9fbb6d81fcc930a16199c"
            same = asset(base,mirror,mirror_rev,next(f for f in tree(mirror,mirror_rev) if f["path"]=="model.safetensors"))
            if same["sha256"] != source["sha256"]:
                raise ValueError("Upstream mirror weight SHA differs")
            extended = next(x for x in items if x["repo"].startswith("jon7009/"))
            rev,repo = extended["metadata"]["revision"],extended["repo"]
            f = next(x for x in tree(repo,rev) if x["path"].lower().endswith("q4_k_m.gguf"))
            a = asset(base,repo,rev,f)
            a["provenance"] = dict(source_mirror=same,declared_base=extended["metadata"]["bases"],
                                   scope="Full upstream safetensors bytes coincide at pinned source revisions")
            all_candidates.append(a)
        ref = (next(a for a in all_refs if a["repo"].startswith("mradermacher/")) if i == 0 else
               next(a for a in all_refs if a["repo"].startswith("ibm-granite/") and "bf16" in a["filename"].lower()))
        unique = {}
        for a in sorted(all_candidates,key=lambda a:a["repo"].lower()):
            unique.setdefault(a["sha256"],[]).append(a)
        fam = dict(base=base,base_source=source,reference=ref,
                   candidates=[v[0] for v in unique.values()],publisher_aliases=[[a["repo"] for a in v] for v in unique.values()])
        families.append(fam)
    (HERE/"frozen-assets.json").write_text(json.dumps(families,indent=2)+"\n",encoding="utf-8")


def acquire(a):
    rdir = HERE / "weights"
    rdir.mkdir(exist_ok=True)
    target = rdir / (a["sha256"] + (".gguf" if a["filename"].lower().endswith(".gguf") else ".safetensors"))
    if target.exists() and target.stat().st_size == a["size"] and digest(target) == a["sha256"]:
        return
    chunk = 8 << 20
    partial = target.with_suffix(".partial")
    journal = target.with_suffix(".chunks")
    old = set(journal.read_text().splitlines()) if partial.exists() and journal.exists() else set()
    with partial.open("ab") as f:
        f.truncate(a["size"])
    pending = [start for start in range(0,a["size"],chunk) if str(start) not in old]
    def get_part(start):
        stop = min(start+chunk,a["size"])-1
        for attempt in range(5):
            try:
                raw = session().get(a["url"]+f"?download=true&range={start}-{stop}&try={attempt}",
                     headers={"Range":f"bytes={start}-{stop}","Accept-Encoding":"identity"},timeout=(18,65))
                if raw.status_code != 206 or raw.headers.get("Content-Range") != f"bytes {start}-{stop}/{a['size']}" or len(raw.content) != stop-start+1:
                    raise IOError(f"Incorrect range {raw.status_code} {raw.headers.get('Content-Range')}")
                with partial.open("r+b") as f:
                    f.seek(start)
                    f.write(raw.content)
                return start
            except (requests.RequestException,OSError):
                if attempt==4: raise
                time.sleep(1+attempt)
    with journal.open("a",encoding="ascii") as log, concurrent.futures.ThreadPoolExecutor(4) as pool:
        for start in pool.map(get_part,pending):
            log.write(str(start)+"\n")
            log.flush()
    if digest(partial) != a["sha256"]:
        journal.unlink(missing_ok=True)
        raise IOError(f"Failed full SHA for {a['repo']}")
    os.replace(partial,target)
    journal.unlink(missing_ok=True)
    print("Verified",a["repo"],a["filename"],a["size"],flush=True)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for raw in iter(lambda:f.read(1<<20),b""):
            sha.update(raw)
    return sha.hexdigest()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["freeze","acquire"])
    p.add_argument("--families",type=int,nargs="+",default=[0,1])
    p.add_argument("--proxy")
    args=p.parse_args()
    if args.command=="freeze":
        freeze()
    else:
        families=json.loads((HERE/"frozen-assets.json").read_bytes())
        for idx in args.families:
            fam=families[idx]
            files=fam["candidates"]+[fam["reference"],fam["base_source"]]
            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                list(pool.map(acquire,files))
