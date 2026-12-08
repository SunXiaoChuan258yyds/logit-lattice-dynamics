"""Resume public GGUF downloads by short verified ranges and require full object SHA."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
import threading
import time

import requests

from acquire import HERE, RAW, PAIRS, load, save, session

BLOCK=4<<20


def file_digest(path):
    h=hashlib.sha256()
    with path.open("rb") as src:
        for data in iter(lambda:src.read(8<<20),b""):
            h.update(data)
    return h.hexdigest()


def fetch(obj,filename,proxy):
    target=RAW/"weights"/(obj["sha256"]+".gguf")
    target.parent.mkdir(exist_ok=True,parents=True)
    if target.exists():
        if file_digest(target)!=obj["sha256"]:
            raise ValueError("Existing final file fails source checksum")
        return
    work=target.with_suffix(".partial")
    old=target.with_suffix(".chunks")
    was=work.exists()
    with work.open("ab") as f:
        f.truncate(obj["size"])
    slots=[(a,min(obj["size"],a+BLOCK)) for a in range(0,obj["size"],BLOCK)]
    # A recovered nonzero range is only a candidate. The final whole-object SHA is
    # mandatory, and one full reread from the immutable source repairs any partial write.
    def present(s,f):
        a,b=s
        for off in [a+(b-a)//2,b-256]:
            f.seek(max(a,off))
            if not any(f.read(min(256,b-a))):
                return False
        return True
    local=threading.local()
    def piece(a,b,attempt=0):
        if not hasattr(local,"http"):
            local.http=session(proxy)
        url=obj["url"]+f"?range={a}-{b-1}&public-replay={attempt}"
        with local.http.get(url,headers={"Range":f"bytes={a}-{b-1}","Accept-Encoding":"identity"},
                            timeout=(18,45),stream=True) as r:
            if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {a}-{b-1}/{obj['size']}":
                raise IOError(f"Unexpected HTTP {r.status_code} range {r.headers.get('Content-Range')}")
            data=r.content
        if len(data)!=b-a:
            raise IOError("Short HTTP range")
        return data
    def get(slot):
        a,b=slot
        errors=[]
        for attempt in range(10):
            try:
                if attempt<2 or b-a <= 1<<20:
                    data=piece(a,b,attempt)
                else:
                    data=b"".join(piece(j,min(b,j+(1<<20)),attempt) for j in range(a,b,1<<20))
                with work.open("r+b") as f:
                    f.seek(a);f.write(data)
                return len(data),len(errors)
            except (requests.RequestException,OSError) as e:
                errors.append(str(e)[:170])
                time.sleep(min(6,attempt+1))
        raise IOError(f"Range {a}..{b} failed: {errors[-1]}")
    recovered=0;retried=0;downloaded=0
    for phase in range(2):
        if was and phase==0:
            with work.open("rb") as f:
                need=[s for s in slots if not present(s,f)]
            recovered=len(slots)-len(need)
        else:
            need=slots
        print(filename,"ranges needed",len(need),"of",len(slots),flush=True)
        with ThreadPoolExecutor(10) as pool:
            tasks={pool.submit(get,s):s for s in need}
            for i,result in enumerate(as_completed(tasks),1):
                amount,retries=result.result()
                downloaded+=amount
                retried+=retries
                if i%64==0: print(filename,i,"/",len(need),flush=True)
        if work.stat().st_size==obj["size"] and file_digest(work)==obj["sha256"]:
            os.replace(work,target)
            old.unlink(missing_ok=True)
            save(RAW/"weight-receipts"/(filename+".json"),dict(object=obj,recovered_blocks_hint=recovered,
                 transferred_bytes_this_process=downloaded,range_retry_count=retried,full_sha_verified=True))
            print("Full SHA verified",filename,obj["sha256"],flush=True)
            return
        print("Retrying entire source after checksum mismatch",filename,flush=True)
    raise ValueError("Pinned object checksum failed after complete reread")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--proxy");args=p.parse_args()
    objects=load(HERE/"objects.json")["objects"]
    for pair in PAIRS:
        for name in pair:
            fetch(objects[name],name,args.proxy)
