"""Pinned native object, bounded public range transport and application byte counters."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from threading import Lock
import time

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/"paper/main.tex").is_file())
DATA=ROOT.parent/"native-holdout-paid-pilot"/"devvexus"
DATA.mkdir(parents=True,exist_ok=True)
OLD=ROOT.parent/"native-holdout-raw"
OBJ=next(x for x in json.loads((HERE.parent/"roster.json").read_bytes())["selected"] if x["repo"].startswith("devvexus/"))
assert OBJ["sha256"]=="e5a83ad9a0eb98ae9d7341104faf274ff49133bfcc84b12e9c8a8d2212c66d2d"
N=32640
W=496648
V=248320
CH=255
PREFIX=262164
U=W+5
assert PREFIX+N*W==OBJ["size"]
ORDER=json.loads((HERE/"order.json").read_bytes())["devvexus"]
SAMPLES=DATA/"raw-pilot"
SAMPLES.mkdir(exist_ok=True)
PREFIXFILE=DATA/"native-prefix.bin"
LOCK=Lock()


def event(name,**fields):
    with LOCK:
        data=dict(utc=datetime.now(timezone.utc).isoformat(),event=name,**fields)
        line=json.dumps(data,separators=(",",":"))
        with (DATA/"progress.ndjson").open("a",encoding="ascii") as f:
            f.write(line+"\n")
        if name not in ("http","row_download"):
            print(line,flush=True)


def put(path,data):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_bytes((json.dumps(data,indent=2,sort_keys=True)+"\n").encode())
    tmp.replace(path)


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()


def guard():
    waiting=False
    while shutil.disk_usage(DATA).free<4*(1<<30):
        if not waiting:
            event("disk_pause",free=shutil.disk_usage(DATA).free)
        waiting=True
        time.sleep(10)
    if waiting:
        event("disk_resumed",free=shutil.disk_usage(DATA).free)


def cpu_guard():
    guard()
    while (ROOT.parent/"public-bpw-replay/benchmark-active.flag").is_file():
        time.sleep(2)


def retrieve(first,last,path,kind):
    import requests
    size=last-first+1
    if path.exists():
        if path.stat().st_size!=size:
            raise ValueError("Unexpected completed range size")
        return path
    guard()
    tmp=path.with_suffix(path.suffix+".part")
    direct=OBJ["url"].replace("huggingface.co","hf-mirror.com")
    routes=((direct,None),(OBJ["url"],"http://127.0.0.1:10808"),(direct,"http://127.0.0.1:10808"),
            (OBJ["url"].replace("huggingface.co","hf.co"),"http://127.0.0.1:10808"))
    attempt=0
    while not tmp.exists() or tmp.stat().st_size<size:
        guard()
        start=first+(tmp.stat().st_size if tmp.exists() else 0)
        url,proxy=routes[attempt%len(routes)]
        count=0
        try:
            with requests.Session() as s:
                s.trust_env=False
                if proxy:s.proxies={"https":proxy,"http":proxy}
                query=url+f"?from={start}&to={last}&paidpilot={OBJ['sha256'][:10]}&a={attempt}"
                with s.get(query,headers={"Range":f"bytes={start}-{last}","Accept-Encoding":"identity"},
                           stream=True,timeout=(15,75)) as res:
                    if res.status_code!=206 or res.headers.get("Content-Range")!=f"bytes {start}-{last}/{OBJ['size']}":
                        raise IOError(f"Unexpected range status {res.status_code}")
                    with tmp.open("ab",buffering=0) as out:
                        for block in res.iter_content(1<<18):
                            if first+out.tell()+len(block)>last+1:
                                raise ValueError("Oversized server range")
                            out.write(block)
                            count+=len(block)
                        os.fsync(out.fileno())
            if tmp.stat().st_size!=size:
                raise IOError("Short server range")
        except (requests.RequestException,OSError) as exc:
            event("transport_retry",kind=kind,requested=start,last=last,written=count,attempt=attempt,error=type(exc).__name__)
            attempt+=1
            time.sleep(min(15,1+attempt))
        finally:
            event("http",kind=kind,first=start,last=last,received=count,route=attempt%4)
    if tmp.stat().st_size!=size:
        raise ValueError("Final range length mismatch")
    tmp.replace(path)
    return path


def sample_path(i):
    return SAMPLES/f"row-{i:05d}.bin"


def download_sample(i):
    start=PREFIX+i*W
    path=retrieve(start,start+W-1,sample_path(i),"pilot")
    return [i,sha(path)]


def pilot():
    prefix=retrieve(0,PREFIX-1,PREFIXFILE,"prefix")
    import struct
    assert struct.unpack("<8siii",prefix.read_bytes()[:20])==(b"_logits_",512,V,128)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(download_sample,ORDER))
    put(DATA/"pilot-ingress.json",dict(order=rows,prefix_sha256=sha(prefix),native_bytes=len(ORDER)*W+PREFIX))
    event("pilot_ingress_complete",rows=len(rows),bytes=len(ORDER)*W+PREFIX)


if __name__=="__main__":
    pilot()
