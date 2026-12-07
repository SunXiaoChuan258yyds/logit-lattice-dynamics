"""Make a resumable, byte-exact offline ZIP of all 30 complete Qwen3.8 source files."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time
from urllib.request import Request,urlopen

from assemble_offline_zip import assemble
from restore_external_inputs import inventory


def prefetch(url,size,hub,workers):
    step=16<<20
    starts=iter(range(0,size,step))
    def read(start):
        end=min(size,start+step)-1
        for attempt in range(8):
            try:
                req=Request(f"{hub}/{url}?download=true&part={start}-{end}&try={attempt}",headers={
                    "Range":f"bytes={start}-{end}","Accept-Encoding":"identity","User-Agent":"python-requests/2.32.3"})
                with urlopen(req,timeout=80) as response:
                    if response.status!=206 or response.headers.get("Content-Range")!=f"bytes {start}-{end}/{size}":
                        raise OSError("Missing or incompatible byte range")
                    value=response.read(end-start+2)
                if len(value)!=end-start+1:
                    raise OSError("Short byte range")
                return value
            except OSError:
                if attempt==7:
                    raise
                time.sleep(min(2**attempt,12))
    with ThreadPoolExecutor(workers) as pool:
        active=deque()
        for _ in range(workers):
            start=next(starts,None)
            if start is not None:
                active.append(pool.submit(read,start))
        while active:
            value=active.popleft().result()
            start=next(starts,None)
            if start is not None:
                active.append(pool.submit(read,start))
            yield value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--hub",default="https://huggingface.co")
    p.add_argument("--workers",type=int,default=5)
    args=p.parse_args()
    rows=[("public-upstream/"+n,size,sha,lambda url=url,size=size:prefetch(url,size,args.hub.rstrip("/"),args.workers))
          for n,url,size,sha in inventory() if n.startswith("qwen38/")]
    if len(rows)!=30 or sum(i[1] for i in rows)!=62119731200:
        raise ValueError("Source inventory changed")
    listing="".join(f"{sha}  {name}\n" for name,_,sha,_ in rows).encode()
    rows.append(("SHA256SUMS.txt",len(listing),hashlib.sha256(listing).hexdigest(),lambda:iter([listing])))
    assemble(args.out,rows)


if __name__=="__main__":
    main()
