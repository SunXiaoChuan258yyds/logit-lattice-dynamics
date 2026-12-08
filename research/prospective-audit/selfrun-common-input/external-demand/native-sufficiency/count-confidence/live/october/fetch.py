"""Acquire only the locked new GGUF by validated ranges, with contiguous resumable staging."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import requests

HERE=Path(__file__).resolve().parent
RAW=HERE/"raw"
WEIGHT=RAW/"october-bartowski.gguf"
SIZE=3013027808
HASH="13c16f426047e2de38cd075bdade4a7bcbc8c774384876f677740cda65f8a983"
REV="4168f45a16a1290d65a4ec0fa312ae917a4c15d6"
SUFFIX=f"/bartowski/Qwen_Qwen3.5-4B-GGUF/resolve/{REV}/Qwen_Qwen3.5-4B-Q4_K_M.gguf"
PROXY="http://127.0.0.1:10808"
ROUTES=(("https://hf-mirror.com",None),("https://huggingface.co",PROXY),("https://hf.co",PROXY),("https://hf-mirror.com",PROXY))
BLOCK=8<<20


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(8<<20),b""):
            h.update(data)
    return h.hexdigest()


def main():
    RAW.mkdir(exist_ok=True)
    if WEIGHT.exists():
        if WEIGHT.stat().st_size!=SIZE or digest(WEIGHT)!=HASH:
            raise ValueError("Existing candidate fails authentication")
        print("Exact candidate already acquired.")
        return
    partial=RAW/"october-bartowski.partial"
    started=time.monotonic()
    mutex=threading.Lock()
    events=RAW/"transfer.ndjson"
    def event(**x):
        with mutex,events.open("a",encoding="utf8") as f:
            f.write(json.dumps(dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),**x))+"\n")
    def part(start):
        end=min(start+BLOCK,SIZE)-1
        for attempt in range(24):
            host,proxy=ROUTES[attempt%len(ROUTES)]
            try:
                with requests.Session() as session:
                    session.trust_env=False
                    if proxy:
                        session.proxies={"https":proxy,"http":proxy}
                    url=host+SUFFIX+f"?octchunk={start}-{end}&attempt={attempt}"
                    with session.get(url,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},
                                     stream=True,timeout=(10,25)) as res:
                        if res.status_code!=206 or res.headers.get("Content-Range")!=f"bytes {start}-{end}/{SIZE}":
                            raise IOError(f"HTTP {res.status_code} incorrect range")
                        data=res.content
                if len(data)!=end-start+1:
                    raise IOError("Short range")
                event(range_start=start,length=len(data),route=host,attempt=attempt)
                return data
            except (OSError,requests.RequestException) as exc:
                event(range_start=start,route=host,error=type(exc).__name__,attempt=attempt)
                time.sleep(min(attempt+1,8))
        raise IOError(f"Range still unavailable beginning at {start}")
    with partial.open("ab") as output,ThreadPoolExecutor(4) as pool:
        start=output.tell()
        if start>SIZE:
            raise ValueError("Invalid partial object size")
        event(resume_offset=start)
        for base in range(start,SIZE,4*BLOCK):
            for data in pool.map(part,range(base,min(base+4*BLOCK,SIZE),BLOCK)):
                output.write(data)
            output.flush()
            if (base-start)//(4*BLOCK)%8==0:
                print(output.tell(),"/",SIZE,flush=True)
        os.fsync(output.fileno())
    if partial.stat().st_size!=SIZE or digest(partial)!=HASH:
        raise ValueError("Final complete weight SHA-256 differs")
    partial.replace(WEIGHT)
    history=[json.loads(l) for l in events.read_text().splitlines()]
    from collections import Counter
    receipt=dict(ref="https://huggingface.co"+SUFFIX,file=WEIGHT.name,size=SIZE,sha256=HASH,
                 retries=sum("error" in x for x in history),successful_ranges=sum("length" in x for x in history),
                 successful_range_bytes=sum(x.get("length",0) for x in history),last_session_seconds=time.monotonic()-started,
                 successful_routes=dict(Counter(x["route"] for x in history if "length" in x)),
                 resume_offsets=[x["resume_offset"] for x in history if "resume_offset" in x])
    (HERE/"weight.json").write_bytes((json.dumps(receipt,indent=2)+"\n").encode())
    print("Full GGUF SHA-256 verified",HASH,flush=True)


if __name__=="__main__":
    main()
