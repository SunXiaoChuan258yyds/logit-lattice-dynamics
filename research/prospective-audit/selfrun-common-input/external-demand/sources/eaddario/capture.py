"""Freeze all public model IDs, card contents and publisher-authorized file metadata."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import requests

HERE=Path(__file__).resolve().parent
LOCAL=HERE/"local-cache"
BASE="https://huggingface.co"
UA={"User-Agent":"research-reproducibility/1.0"}


def hashbytes(blob):
    return sha256(blob).hexdigest()


def read(name):
    return json.loads((HERE/name).read_bytes())


def write(name,obj):
    path=HERE/name
    data=(json.dumps(obj,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError("Changed record: "+str(path))
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_bytes(data)


def freeze(proxy):
    LOCAL.mkdir(exist_ok=True)
    def get(url):
        r=requests.get(url,proxies={"https":proxy} if proxy else {},headers=UA,timeout=(15,60))
        r.raise_for_status()
        return r
    path=HERE/"repositories.json"
    if path.exists():
        items=read("repositories.json")["models"]
    else:
        response=get(BASE+"/api/models?author=eaddario&limit=1000&full=true")
        items={r["id"]:dict(head=r["sha"],created=r["createdAt"],modified=r["lastModified"]) for r in response.json()}
        assert len(items)==36 and "next" not in response.links
        write("repositories.json",dict(census_date="2026-12-08",url=response.request.url,models=items))
    def one(item):
        name,meta=item; rev=meta["head"]; short=name.split("/")[1]
        repo=get(f"{BASE}/api/models/{name}/revision/{rev}?blobs=true").json()
        assert repo["sha"]==rev and repo["id"]==name
        files={}
        for s in repo["siblings"]:
            if s["rfilename"].lower().endswith(".gguf"):
                files[s["rfilename"]]=dict(size=s["size"],sha256=s.get("lfs",{}).get("sha256"),blob=s.get("blobId"))
        url=f"{BASE}/{name}/raw/{rev}/README.md"
        if any(s["rfilename"]=="README.md" for s in repo["siblings"]):
            blob=get(url).content
            (LOCAL/(short+".md")).write_bytes(blob)
            info=dict(sha256=hashbytes(blob),bytes=len(blob),raw=url,display=f"{BASE}/{name}/blob/{rev}/README.md")
        else:
            info=None
        extra={x["rfilename"]:dict(size=x["size"],oid=x["blobId"],sha256=x.get("lfs",{}).get("sha256"))
               for x in repo["siblings"] if not x["rfilename"].lower().endswith(".gguf")}
        return name,dict(**meta,card=info,files=files,declared_license=(repo.get("cardData") or {}).get("license")),extra
    with ThreadPoolExecutor(6) as pool:
        found=list(pool.map(one,sorted(items.items())))
    inv={k:m for k,m,extra in found}
    write("inventory.json",inv)
    write("other-files.json",{k:extra for k,m,extra in found})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--proxy")
    freeze(p.parse_args().proxy)
