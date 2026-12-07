"""Restore the large public inputs to a user-chosen volume using the pinned digests."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import time
from urllib.parse import quote
from urllib.request import Request,urlopen

ROOT=Path(__file__).resolve().parents[1]


def inventory():
    manifest=json.loads((ROOT/"results/reference-storage/publisher-manifest.json").read_bytes())
    source=json.loads((ROOT/"results/reference-storage/source-verification.json").read_bytes())
    mapping={"reference":"teacher","candidate-xestrata":"A","candidate-turboderp-exl3-3.05bpw":"B"}
    data=[]
    for entry in manifest["files"]:
        match=re.fullmatch(r"([^/]+)/wiki2_r(\d+)\.f32",entry["path"])
        if match and match[1] in mapping and int(match[2])<10:
            expected=source["cases"][int(match[2])]["sha256"][mapping[match[1]]]
            if expected!=entry["sha256"]:
                raise ValueError("Archived source and publisher digests disagree")
            path="datasets/jyohukuchan/qwen38-flash-next-bf16-logits/resolve/"+source["dataset"]+"/"+entry["path"]
            data.append(("qwen38/"+entry["path"],path,entry["bytes"],expected))
    if len(data)!=30 or sum(r[2] for r in data)!=62119731200:
        raise ValueError("Unexpected Qwen 3.8 inventory")
    market=json.loads((ROOT/"experiments/market_sources.json").read_bytes())
    for key,(repo,rev,file,size,sha) in market["models"].items():
        data.append(("qwen35/"+key+".gguf",repo+"/resolve/"+rev+"/"+quote(file,safe=""),size,sha))
    return data


def checksum(path):
    with path.open("rb") as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(8<<20),b""):
            h.update(block)
    return h.hexdigest()


def source_chunks(url,size,hub,start=0):
    while start<size:
        end=min(size,start+(32<<20))-1
        for attempt in range(6):
            try:
                request=Request(f"{hub}/{url}?download=true&range={start}-{end}&attempt={attempt}",
                    headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity","User-Agent":"python-requests/2.32.3"})
                with urlopen(request,timeout=120) as resp:
                    if resp.status!=206 or resp.headers.get("Content-Range")!=f"bytes {start}-{end}/{size}":
                        raise IOError("Source did not return the specified range")
                    blob=resp.read(end-start+2)
                if len(blob)!=end-start+1:
                    raise IOError("Unexpected response length")
                break
            except OSError:
                if attempt==5:
                    raise
                time.sleep(attempt+1)
        yield blob
        start=end+1


def restore(dest,entry,hub):
    name,url,size,sha=entry
    file=dest/name
    file.parent.mkdir(parents=True,exist_ok=True)
    if file.exists():
        if file.stat().st_size==size and checksum(file)==sha:
            return
        raise FileExistsError(f"Existing file differs from immutable source: {file}")
    tmp=file.with_suffix(file.suffix+".partial")
    start=tmp.stat().st_size if tmp.exists() else 0
    if start>size:
        raise ValueError(f"Invalid partial length: {tmp}")
    with tmp.open("ab") as out:
        for blob in source_chunks(url,size,hub,start):
            out.write(blob)
            out.flush()
    if checksum(tmp)!=sha:
        raise ValueError(f"Source digest mismatch; preserved partial file {tmp}")
    tmp.replace(file)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,help="destination on a volume with sufficient free space")
    parser.add_argument("--group",choices=("qwen35","qwen38","all"),default="all")
    parser.add_argument("--hub",default="https://huggingface.co")
    parser.add_argument("--list",action="store_true")
    args=parser.parse_args()
    entries=[e for e in inventory() if args.group=="all" or e[0].startswith(args.group+"/")]
    if args.list:
        for name,_,size,sha in entries:
            print(sha,size,name)
    else:
        if args.out is None:
            parser.error("--out or --list required")
        args.out.mkdir(parents=True,exist_ok=True)
        needed=sum(max(0,size-(args.out/(name+".partial")).stat().st_size)
                   if (args.out/(name+".partial")).exists() else size
                   for name,_,size,_ in entries if not (args.out/name).exists())
        if shutil.disk_usage(args.out).free<needed:
            parser.error(f"Restoration requires {needed:,} additional bytes on {args.out}")
        for entry in entries:
            restore(args.out,entry,args.hub.rstrip("/"))
            print(entry[0],entry[2],entry[3],flush=True)
