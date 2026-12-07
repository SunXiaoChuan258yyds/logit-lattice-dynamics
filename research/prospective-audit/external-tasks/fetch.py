"""Resume verified contiguous HTTP ranges into one file per pinned GGUF."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
from threading import Lock
import time

import requests

HERE=Path(__file__).resolve().parent
CHUNK=12<<20


def digest(p):
    with p.open("rb") as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(8<<20),b""):h.update(b)
    return h.hexdigest()


def fetch(work,proxy,workers):
    w=work/"weights";w.mkdir(parents=True,exist_ok=True)
    inv=json.loads((HERE/"inputs.json").read_bytes());items={}
    for release in inv["catalogs"]:
        for f in release["files"]:
            if f["role"]!="out-of-frame":
                name=f["id"];items[name]={**f,"url":f"https://huggingface.co/{release['repo']}/resolve/{release['revision']}/{f['file']}"}
    lock=Lock();ledger=work/"transport.json"
    data=json.loads(ledger.read_bytes()) if ledger.exists() else {"started_unix":time.time(),"chunk":CHUNK,"done":{}}
    assert data["chunk"]==CHUNK
    jobs=[]
    for k,item in items.items():
        dest=w/(k+".gguf")
        if dest.exists():
            assert dest.stat().st_size==item["bytes"] and digest(dest)==item["sha256"]
            continue
        part=w/(k+".part");part.touch(exist_ok=True)
        complete=set(data["done"].setdefault(k,[]))
        jobs.extend((i,k) for i in range(0,item["bytes"],CHUNK) if i not in complete)
    def transfer(job):
        i,k=job;item=items[k];size=item["bytes"];stop=min(i+CHUNK,size)-1
        for n in range(16):
            try:
                u=item["url"]+"?external_range="+str(i)+"-"+str(time.time_ns())
                with requests.get(u,proxies={"https":proxy} if proxy else None,headers={"Accept-Encoding":"identity","Range":f"bytes={i}-{stop}"},stream=True,timeout=(18,45)) as r:
                    r.raise_for_status()
                    if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {i}-{stop}/{size}":raise ValueError("Wrong range")
                    raw=r.content
                if len(raw)!=stop-i+1:raise ValueError("Short response")
                with lock:
                    with (w/(k+".part")).open("r+b") as f:f.seek(i);f.write(raw)
                    if i not in data["done"][k]:data["done"][k].append(i)
                    tmp=ledger.with_suffix(".tmp");tmp.write_text(json.dumps(data));os.replace(tmp,ledger)
                    if len(data["done"][k])==(size+CHUNK-1)//CHUNK:
                        part=w/(k+".part")
                        if part.stat().st_size!=size or digest(part)!=item["sha256"]:raise RuntimeError("Wrong complete SHA for "+k)
                        os.replace(part,w/(k+".gguf"));print(k,"verified",size,flush=True)
                return
            except (requests.RequestException,OSError,ValueError) as e:
                print(k,i,n+1,type(e).__name__,flush=True);time.sleep(min(10,n+1))
        raise RuntimeError("Download failed after 16 attempts "+k)
    with ThreadPoolExecutor(workers) as pool:
        futures=[pool.submit(transfer,j) for j in sorted(jobs)]
        for f in as_completed(futures):f.result()
    for k,item in items.items():
        dest=w/(k+".gguf")
        if dest.exists():continue
        part=w/(k+".part")
        if part.stat().st_size!=item["bytes"] or digest(part)!=item["sha256"]:raise ValueError("Incomplete "+k)
        os.replace(part,dest)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--work",required=True,type=Path);p.add_argument("--proxy");p.add_argument("--workers",type=int,default=20)
    a=p.parse_args();fetch(a.work,a.proxy,a.workers)

