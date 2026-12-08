"""Fetch charged public byte ranges and the one new pinned model. This stage reads no candidate logits."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import threading
import time
import requests

from plan import HERE,RAW,CROSS,DEPOT,read,freeze,file_hash

ROUTES=(("https://hf-mirror.com",None),("https://huggingface.co","http://127.0.0.1:10808"),
        ("https://hf.co","http://127.0.0.1:10808"),("https://hf-mirror.com","http://127.0.0.1:10808"))


def fetch(kind):
    plan=read(HERE/"draw.json")
    obj=plan["weights"]["i1"] if kind=="weight" else plan["teacher"]
    urlpath=f'/{obj["repo"]}/resolve/{obj["revision"]}/{obj.get("file",obj.get("filename"))}'
    size=obj["size"]
    RAW.mkdir(exist_ok=True)
    notes=RAW/(kind+"-transfer.ndjson")
    lock=threading.Lock()
    def log(x):
        with lock,notes.open("a",encoding="utf8") as fp:fp.write(json.dumps(x)+"\n")
    def get(start,stop):
        for i in range(32):
            host,proxy=ROUTES[i%4]
            try:
                with requests.Session() as s:
                    s.trust_env=False
                    if proxy:s.proxies={"https":proxy,"http":proxy}
                    with s.get(host+urlpath+f"?bh={start}.{stop}.{i}",stream=True,timeout=(12,40),
                               headers={"Accept-Encoding":"identity","Range":f"bytes={start}-{stop-1}"}) as r:
                        if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {start}-{stop-1}/{size}":
                            raise IOError("wrong partial HTTP response")
                        blob=r.content
                if len(blob)!=stop-start:raise IOError("short response")
                log(dict(time=time.time(),start=start,stop=stop,bytes=len(blob),sha256=sha256(blob).hexdigest(),host=host,try_index=i))
                return blob
            except (OSError,requests.RequestException) as e:
                log(dict(time=time.time(),start=start,stop=stop,error=type(e).__name__,try_index=i,host=host))
                time.sleep(min(i+1,8))
        raise IOError(f"Failed range {start}..{stop}")
    start_time=time.monotonic();cpu=time.process_time()
    if kind=="weight":
        target=RAW/"i1.gguf"; partial=RAW/"i1.partial"
        if target.exists():
            assert target.stat().st_size==size and file_hash(target)==obj["sha256"]
            if (HERE/"weight.json").exists():return
            raise ValueError("Verified model exists without transfer ledger; reconstruct receipt before proceeding")
        step=8<<20
        with partial.open("ab") as out,ThreadPoolExecutor(4) as pool:
            for base in range(out.tell(),size,4*step):
                offsets=range(base,min(base+4*step,size),step)
                for b in pool.map(lambda a:get(a,min(a+step,size)),offsets):out.write(b)
                out.flush()
            os.fsync(out.fileno())
        assert file_hash(partial)==obj["sha256"] and partial.stat().st_size==size
        partial.replace(target)
        extra=dict(weight_sha256=obj["sha256"],weight_bytes=size)
    else:
        ranges=read(CROSS/"ranges.json")
        width=ranges["row_bytes"]; head=ranges["header_bytes"]
        dest=RAW/"teacher";dest.mkdir(exist_ok=True)
        def piece(item):
            c,j=item
            a=head+(383*c+j-384)*width; b=a+4*width
            file=dest/f"{c}-{j}.bin"
            if file.exists():
                recorded=[x for x in map(json.loads,notes.read_text().splitlines()) if x["start"]==a and "sha256" in x]
                assert recorded and file_hash(file)==recorded[-1]["sha256"] and file.stat().st_size==b-a
            else:
                data=get(a,b)
                tmp=file.with_suffix(".tmp");tmp.write_bytes(data);tmp.replace(file)
            return dict(chunk=c,start=j,rows=4,bytes=b-a,offset=a,sha256=file_hash(file),file=file.name)
        jobs=[(c,j) for c in plan["blocks"] for j in plan["frames"][str(c)]["positions"][::4]]
        with ThreadPoolExecutor(4) as pool:
            result=list(pool.map(piece,jobs))
        assert len(result)==128 and len({r["offset"] for r in result})==128
        extra=dict(source_sha256=obj["sha256"],source_revision=obj["revision"],captured=result)
    events=list(map(json.loads,notes.read_text().splitlines()))
    extra.update(transfer_seconds=time.monotonic()-start_time,process_cpu_seconds=time.process_time()-cpu,
                 successful_http_ranges=sum("bytes" in x for x in events),successful_response_payload_bytes=sum(x.get("bytes",0) for x in events),
                 attempts_with_errors=sum("error" in x for x in events),endpoint_suffix=urlpath)
    freeze(HERE/(kind+".json"),extra)
    print(kind,extra["successful_response_payload_bytes"],extra["transfer_seconds"],flush=True)


if __name__=="__main__":
    if sys.argv[1] not in ("weight","teacher"):raise SystemExit("expected weight or teacher")
    fetch(sys.argv[1])
