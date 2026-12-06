"""Replay immutable marketed Qwen3.5 text quantizations on native llama.cpp."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np

from rank_native_api import Runtime, Model
from rank_native_gguf import digest_file
from rank_native_collect import write_json

SOURCE = json.loads(Path(__file__).with_name("market_sources.json").read_text())
DEFAULT = Path("build/q35-market")
BINARY = Path("build/native-ranking/llama-bin")


def acquire(root, name, hub):
    repo, rev, filename, size, checksum = SOURCE["models"][name]
    url = f"{hub}/{repo}/resolve/{rev}/{quote(filename, safe='')}"
    target = root / (name + ".gguf")
    if target.is_file():
        if target.stat().st_size != size or digest_file(target) != checksum:
            raise ValueError(f"Existing {name} checkpoint is invalid")
        return target
    chunk = 8 << 20
    staging = target.with_suffix(".partial")
    marker = target.with_suffix(".parts")
    complete = set(marker.read_text().splitlines()) if staging.exists() and marker.exists() else set()
    with staging.open("ab") as stream:
        stream.truncate(size)
    def part(start):
        stop = min(start + chunk, size) - 1
        for attempt in range(6):
            try:
                req = Request(url + f"?download=true&part={start}-{stop}&attempt={attempt}", headers={
                    "Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity", "User-Agent":"python-requests/2.32.3"})
                with urlopen(req,timeout=90) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{stop}/{size}":
                        raise IOError(f"Invalid model range header {name} {start}")
                    raw = response.read(stop-start+2)
                if len(raw) != stop-start+1:
                    raise IOError("Incomplete response")
                with staging.open("r+b") as stream:
                    stream.seek(start)
                    stream.write(raw)
                return str(start)
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(1+attempt)
    starts = [start for start in range(0,size,chunk) if str(start) not in complete]
    with marker.open("a",encoding="ascii") as log, ThreadPoolExecutor(6) as pool:
        for completed in pool.map(part,starts):
            log.write(completed+"\n")
            log.flush()
    if digest_file(staging) != checksum:
        marker.unlink(missing_ok=True)
        raise ValueError(f"Failed full upstream checksum for {name}")
    staging.replace(target)
    marker.unlink(missing_ok=True)
    return target


def panel(root):
    rows = json.loads((root/"metadata/corpus/all-cases.json").read_bytes())["cases"]
    cases = []
    for case in rows:
        name, ids = case["id"], case["token_ids"]
        offset = 55 if name.startswith("wiki2_r") else 0
        n = len(ids)-offset
        positions = []
        for s in range(8):
            interval = range(offset+s*n//8,offset+(s+1)*n//8)
            positions.append(min(interval,key=lambda j: hashlib.sha256(f"market-v1|{name}|{j}".encode()).digest()))
        cases.append((name,ids,positions))
    if len(cases)!=21 or len({c[0] for c in cases})!=21:
        raise ValueError("Expected all 21 separate cases")
    return cases


def run(args):
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    file = acquire(root,args.name,args.hub)
    if args.fetch_only:
        print(args.name, "verified")
        return
    rows = panel(root)
    rt = Runtime(args.dll)
    start = time.perf_counter()
    model = Model(rt,file,threads=4,context_size=args.context,embeddings=False)
    try:
        if model.v != SOURCE["width"]:
            raise ValueError(f"Vocabulary mismatch: {model.v}")
        out = root / (args.name+".npy")
        tmp = out.with_suffix(".partial.npy")
        scores = np.lib.format.open_memmap(tmp,mode="w+",dtype="<f4",shape=(len(rows)*8,model.v))
        for i,(name,ids,positions) in enumerate(rows):
            if len(ids)>args.context:
                raise ValueError("Context too small for unchunked capture")
            begin=time.perf_counter()
            z,_ = model.decode(ids,[j+1 for j in positions])
            if not np.isfinite(z).all():
                raise ArithmeticError(f"Nonfinite native output in {name}")
            scores[i*8:i*8+8] = z
            print(args.name,name,len(ids),round(time.perf_counter()-begin,2),flush=True)
        scores.flush()
        del scores
        os.replace(tmp,out)
    finally:
        model.close()
    write_json(root/(args.name+"-run.json"),dict(candidate=args.name,gguf=SOURCE["models"][args.name],
        sha256=digest_file(out),runtime_sha256=digest_file(args.dll/"llama.dll"),seconds=time.perf_counter()-start,
        host=platform.platform(),cpu=platform.processor(),context=args.context,threads=4,backend="cpu",
        documents=[dict(case=n,positions=pos,n_tokens=len(ids)) for n,ids,pos in rows]))
    if args.drop_model:
        file.unlink()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("name",choices=SOURCE["models"])
    p.add_argument("--root",type=Path,default=DEFAULT)
    p.add_argument("--dll",type=Path,default=BINARY)
    p.add_argument("--context",type=int,default=8192)
    p.add_argument("--fetch-only",action="store_true")
    p.add_argument("--drop-model",action="store_true",help="Remove this verified, re-downloadable working copy after capture")
    p.add_argument("--hub",default="https://huggingface.co")
    run(p.parse_args())
