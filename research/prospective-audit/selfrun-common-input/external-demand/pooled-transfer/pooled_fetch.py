"""Acquire the authorized native fragments and preserve each as a compact, completely reversible byte stream."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import threading
import time
import zlib
import requests
from draw_panel import HERE,ROOT,CROSS,read,freeze,file_hash

RAW=HERE/"raw";STORE=RAW/"segments";W=496648
def restore(blob):
    tag,payload=blob[:1],zlib.decompress(blob[1:])
    if tag==b"P":
        n=len(payload)//2;out=bytearray(len(payload));out[::2]=payload[:n];out[1::2]=payload[n:]
        return bytes(out)
    if tag==b"N":return payload
    raise ValueError("Invalid native range encoding")

def download():
    sample=read(HERE/"sample.json");spec=(HERE/"sample.json").relative_to(ROOT).as_posix()
    assert subprocess.check_output(["git","show","ff6b8d7:"+spec],cwd=ROOT)==(HERE/"sample.json").read_bytes()
    manifest=read(HERE/"source.json") if (HERE/"source.json").exists() else None
    pinned={r["file"]:r for r in manifest["segments"]} if manifest else {}
    if manifest and all((STORE/r["file"]).exists() for r in manifest["segments"]):
        for row in manifest["segments"]:
            payload=(STORE/row["file"]).read_bytes();native=restore(payload)
            assert sha256(payload).hexdigest()==row["compressed_sha256"]
            assert len(native)==row["bytes"] and sha256(native).hexdigest()==row["native_sha256"]
        print("All 256 archived public ranges restored against their original hashes.")
        return
    source=sample["teacher"];layout=read(CROSS/"ranges.json")
    path=f'/{source["repo"]}/resolve/{source["revision"]}/{source["filename"]}'
    assert layout["row_bytes"]==W
    STORE.mkdir(parents=True,exist_ok=True);events=RAW/"transfers.ndjson";lock=threading.Lock()
    def log(event):
        with lock,events.open("a",encoding="utf8") as fp:fp.write(json.dumps(event)+"\n")
    def fetch(c,j,a,b):
        routes=[("https://hf-mirror.com",None),("https://huggingface.co","http://127.0.0.1:10808"),
                ("https://hf.co","http://127.0.0.1:10808"),("https://hf-mirror.com","http://127.0.0.1:10808")]
        for k in range(64):
            host,proxy=routes[k%4];meter=0;t=time.perf_counter()
            try:
                with requests.Session() as s:
                    s.trust_env=False
                    if proxy:s.proxies={"https":proxy}
                    with s.get(host+path+f"?pooled={a}.{b}.{k}",stream=True,timeout=(10,35),
                               headers={"Range":f"bytes={a}-{b-1}","Accept-Encoding":"identity"}) as r:
                        if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {a}-{b-1}/{source['size']}":raise IOError("Invalid HTTP range")
                        data=bytearray()
                        for piece in r.iter_content(65536):
                            data.extend(piece);meter+=len(piece)
                if len(data)!=b-a:raise IOError("Short response")
                log(dict(time=time.time(),chunk=c,j=j,start=a,stop=b,host=host,attempt=k+1,received=meter,wall=time.perf_counter()-t,ok=True))
                return bytes(data)
            except (OSError,requests.RequestException) as e:
                log(dict(time=time.time(),chunk=c,j=j,start=a,stop=b,host=host,attempt=k+1,received=meter,wall=time.perf_counter()-t,ok=False,error=type(e).__name__))
                time.sleep(min(k+1,10))
        raise IOError(f"Exhausted range routes for {c}/{j}")
    def get(key):
        c,j=key;name=f"{c}-{j}.z";file=STORE/name;receipt=STORE/(name+".json")
        a=layout["header_bytes"]+(c*383+j-384)*W;b=a+4*W
        if receipt.exists():
            r=read(receipt);assert file_hash(file)==r["compressed_sha256"] and sha256(restore(file.read_bytes())).hexdigest()==r["native_sha256"]
            return r
        if file.exists() and name in pinned:
            r=pinned[name];blob=file.read_bytes()
            assert sha256(blob).hexdigest()==r["compressed_sha256"] and sha256(restore(blob)).hexdigest()==r["native_sha256"]
            return r
        if file.exists():raise ValueError("Unreceipted native fragment retained")
        native=fetch(c,j,a,b);t=time.perf_counter()
        encoded=min((b"N"+zlib.compress(native,6), b"P"+zlib.compress(native[::2]+native[1::2],6)),key=len)
        assert restore(encoded)==native
        temp=file.with_suffix(".tmp");temp.write_bytes(encoded);temp.replace(file)
        r=dict(chunk=c,first=j,offset=a,bytes=len(native),native_sha256=sha256(native).hexdigest(),
               file=name,compressed_bytes=len(encoded),compressed_sha256=sha256(encoded).hexdigest(),coding_wall=time.perf_counter()-t)
        if manifest:
            original=pinned[name]
            for k in ("native_sha256","compressed_sha256","offset","bytes","compressed_bytes"):assert original[k]==r[k]
            r=original
        freeze(receipt,r);return r
    t=time.perf_counter();cpu=time.process_time()
    tasks=[(c,j) for c in sample["blocks"] for j in sample["positions"][str(c)][::4]]
    with ThreadPoolExecutor(4) as pool:rows=list(pool.map(get,tasks))
    if manifest:
        assert rows==manifest["segments"]
        print("Missing source ranges reacquired against all frozen hashes.")
        return
    e=[json.loads(l) for l in events.read_text().splitlines()]
    assert len(rows)==256 and len(set(a["offset"] for a in rows))==256 and sum(x["bytes"] for x in rows)==508567552
    freeze(HERE/"source.json",dict(sample_commit="ff6b8d7",source_oid=source["sha256"],segments=rows,
          successful_requests=sum(x["ok"] for x in e),failed_requests=sum(not x["ok"] for x in e),
          successful_bytes=sum(x["received"] for x in e if x["ok"]),observed_failed_bytes=sum(x["received"] for x in e if not x["ok"]),
          delivered_native_bytes=sum(x["bytes"] for x in rows),compressed_bytes=sum(x["compressed_bytes"] for x in rows),
          acquisition_wall=time.perf_counter()-t,acquisition_cpu=time.process_time()-cpu,
          transfer_ledger_sha256=file_hash(events)))
    print("Native panel",sum(x["compressed_bytes"] for x in rows),"compressed bytes",flush=True)
if __name__=="__main__":download()
