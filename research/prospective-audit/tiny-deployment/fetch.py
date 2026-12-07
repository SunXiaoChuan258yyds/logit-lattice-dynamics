"""Fetch each frozen model once, resume partial files and verify complete publisher digests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time
import requests

HERE = Path(__file__).resolve().parent


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):
            h.update(b)
    return h.hexdigest()


def fetch(item, folder, proxy):
    dest=folder/(item["id"]+".gguf")
    size=item["bytes"]
    if dest.exists():
        if dest.stat().st_size!=size or sha(dest)!=item["sha256"]:
            raise ValueError("Existing GGUF differs: "+dest.name)
        return
    part=dest.with_suffix(".part")
    for attempt in range(12):
        start=part.stat().st_size if part.exists() else 0
        if start==size:
            break
        try:
            url=item["url"]+"?tiny_deployment="+str(start)+"-"+str(time.time_ns())
            headers={"Accept-Encoding":"identity","Range":f"bytes={start}-"}
            with requests.get(url,headers=headers,proxies={"https":proxy} if proxy else None,
                              timeout=(15,45),stream=True) as r:
                r.raise_for_status()
                if r.status_code==206:
                    section=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",r.headers.get("Content-Range",""))
                    if not section or int(section[1])!=start or int(section[3])!=size:
                        raise ValueError("Server returned another byte range")
                elif r.status_code!=200 or start or int(r.headers.get("Content-Length",size))!=size:
                    raise ValueError("Server did not serve the requested bytes")
                with part.open("ab") as f:
                    for chunk in r.iter_content(1<<20):
                        if f.tell()+len(chunk)>size:
                            raise ValueError("Response exceeds registered size")
                        f.write(chunk)
        except (OSError,ValueError,requests.RequestException) as exc:
            print(item["id"],"retry",attempt+1,"from",start,type(exc).__name__,flush=True)
            time.sleep(min(2+attempt,10))
    if not part.exists() or part.stat().st_size!=size or sha(part)!=item["sha256"]:
        raise ValueError("Incomplete or mismatched download: "+item["id"])
    part.replace(dest)
    print(item["id"],size,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--proxy")
    args=p.parse_args()
    folder=args.work/"weights"
    folder.mkdir(parents=True,exist_ok=True)
    items=[x for x in json.loads((HERE/"inputs.json").read_bytes())["catalog"] if x["role"] in ("candidate","reference")]
    with ThreadPoolExecutor(max_workers=7) as pool:
        list(pool.map(lambda i:fetch(i,folder,args.proxy),items))
