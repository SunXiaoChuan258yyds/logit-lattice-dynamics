"""Recover checksummed public results and cross-check each displayed maker run against the native log."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import re

import requests

from collect import HERE, QHOME, h, save

PUB = HERE/"public"
BASE = QHOME+"/data/export"
TAG = "f958b9e857fc8b16db70ebc37bf2c18ac2673d351461b47ff0da3ca6ce58d9df"


def archive(name,data):
    path=PUB/(name+".gz")
    if path.exists():
        assert gzip.decompress(path.read_bytes())==data
    else:
        path.write_bytes(gzip.compress(data,mtime=0))


def retrieve(proxy):
    PUB.mkdir(exist_ok=True)
    def get(url):
        r=requests.get(url,proxies={"https":proxy} if proxy else {},timeout=(15,90))
        r.raise_for_status()
        return r.content
    manifest=json.loads(get(BASE+"/manifest.json"))
    names={f["name"]:f["sha256"] for f in manifest["files"]}
    assert names["quantdiff-full.json"]==TAG
    for name in ["quantdiff-full.json","quantdiff-quants.json"]:
        blob=get(BASE+"/"+name)
        assert h(blob)==names[name]
        archive(name,blob)
    main=get(QHOME+"/data/quantdiff.json")
    archive("quantdiff-live-20261208.json",main)
    qh=json.loads((HERE/"qwen-harness.json").read_bytes())
    qr=qh["report_source"]
    original=get(qr["url"])
    assert h(original)==qr["sha256"]
    archive("qwen-harness-original.json",original)
    menu=json.loads((HERE/"maker-menus.json").read_bytes())
    tasks=[t for batch in menu["groups"].values() for t in batch]
    def verify(t):
        raw=get(t["log_url"])
        name=t["run_id"]
        data=raw.decode("utf-8",errors="replace")
        row=re.search(r"Mean\s+KLD:\s+([0-9.]+)\s*(?:±|\+/?-)\s*([0-9.]+)",data)
        assert row,(name,data[-500:])
        archive(name+".kld.log",raw)
        quant=t["quant"]
        u="https://huggingface.co/api/models/"+quant["repo"]+"/revision/"+quant["revision"]+"?blobs=true"
        repo=json.loads(get(u))
        assert repo["sha"]==quant["revision"]
        want,=[f for f in repo["siblings"] if f["rfilename"]==quant["filename"]]
        assert (want["size"],want["lfs"]["sha256"])==(quant["size_bytes"],quant["sha256"])
        return name,dict(file_sha256=quant["sha256"],weight_index_url=u,raw_log_url=t["log_url"],
                         raw_log_sha256=h(raw),native_mean=row[1],native_se=row[2])
    with ThreadPoolExecutor(4) as pool:
        receipts=dict(pool.map(verify,tasks))
    save(HERE/"native-log-check.json",dict(snapshot=manifest["version"],manifest=manifest,
         live_db=dict(url=QHOME+"/data/quantdiff.json",sha256=h(main)),records=receipts))
    return receipts


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--proxy")
    retrieve(p.parse_args().proxy)

