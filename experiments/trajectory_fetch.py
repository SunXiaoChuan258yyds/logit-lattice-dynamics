"""Fetch and verify the public Pythia checkpoints and EWT train corpus into a private cache."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import requests

STEPS = (0, 512, 4000, 16000, 32000, 64000, 96000, 143000)
REPO = "EleutherAI/pythia-70m"
FILES = ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
_SLICES = concurrent.futures.ThreadPoolExecutor(max_workers=32)


def digest(path, git_blob=False):
    hasher = hashlib.sha1() if git_blob else hashlib.sha256()
    if git_blob:
        hasher.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def acquire(url, target, expected, git_blob=False, reuse=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and digest(target, git_blob)==expected:
        return
    if reuse and reuse.is_file() and digest(reuse, git_blob)==expected:
        shutil.copyfile(reuse, target)
        return
    for attempt in range(5):
        part = target.with_suffix(target.suffix+".partial")
        try:
            with requests.get(url, stream=True, timeout=(25,120), params={"download":"true","attempt":attempt}) as response:
                response.raise_for_status()
                with part.open("wb") as f:
                    for block in response.iter_content(2**20):
                        f.write(block)
            if digest(part, git_blob)!=expected:
                raise ValueError(f"Digest mismatch for {target.name}")
            part.replace(target)
            return
        except (requests.RequestException, ValueError) as exc:
            print(f"retry {target.parent.name}/{target.name}: {type(exc).__name__}",flush=True)
            if attempt==4:
                raise
            time.sleep(2+attempt)


def metadata(url, **kwargs):
    for attempt in range(5):
        try:
            resp=requests.get(url,timeout=40,**kwargs)
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException,ValueError):
            if attempt==4:
                raise
            time.sleep(2+attempt)


def acquire_weights(url, path, expected, size):
    if path.exists() and digest(path)==expected:
        return
    pieces=path.parent/"parts"
    pieces.mkdir(parents=True,exist_ok=True)
    width=8*2**20
    def fetch(k):
        lo=k*width
        hi=min(size,lo+width)-1
        filename=pieces/str(k)
        if filename.exists() and filename.stat().st_size==hi-lo+1:
            return filename
        for attempt in range(8):
            temp=filename.with_suffix(".part")
            done=temp.stat().st_size if temp.exists() else 0
            if done==hi-lo+1:
                temp.replace(filename)
                return filename
            session=requests.Session()
            origin=url
            if os.environ.get("TRAJECTORY_MIRROR") and (k+attempt)%2==0:
                origin=url.replace("huggingface.co",os.environ["TRAJECTORY_MIRROR"],1)
                session.trust_env=False
            try:
                with session.get(origin,headers={"Range":f"bytes={lo+done}-{hi}"},params={"download":"1","chunk":k,"offset":done,"try":attempt},stream=True,timeout=(25,80)) as reply:
                    reply.raise_for_status()
                    if reply.status_code!=206 or reply.headers.get("Content-Range")!=f"bytes {lo+done}-{hi}/{size}":
                        raise ValueError("Unexpected range response")
                    with temp.open("ab") as out:
                        for block in reply.iter_content(32*1024):
                            out.write(block)
                    if temp.stat().st_size!=hi-lo+1:
                        raise ValueError("Incomplete range")
                    temp.replace(filename)
                    return filename
            except (requests.RequestException,ValueError):
                if attempt==7:
                    raise
            finally:
                session.close()
    paths=list(_SLICES.map(fetch,range((size+width-1)//width)))
    assembled=path.with_suffix(".assembled")
    with assembled.open("wb") as out:
        for piece in paths:
            with piece.open("rb") as stream: shutil.copyfileobj(stream,out)
    if digest(assembled)!=expected:
        raise ValueError(f"Official LFS SHA-256 mismatch for {path}")
    assembled.replace(path)


def fetch_step(cache, step, reuse, compact=False):
    revision_name=f"step{step}"
    info=metadata(f"https://huggingface.co/api/models/{REPO}/revision/{revision_name}",params={"blobs":"true"})
    revision=info["sha"]
    files={v["rfilename"]:v for v in info["siblings"]}
    result={"revision":revision, "official_files":{}}
    for name in FILES:
        v=files[name]
        is_git="lfs" not in v
        expected=v["blobId"] if is_git else v["lfs"]["sha256"]
        path=cache/str(step)/name
        url=f"https://huggingface.co/{REPO}/resolve/{revision}/{name}"
        if name=="model.safetensors" and not (reuse and (reuse/name).is_file() and digest(reuse/name)==expected):
            parts=path.parent/"parts"
            retained=sum(x.stat().st_size for x in parts.glob("*") if x.is_file())
            packed=files.get("pytorch_model.bin",{})
            use_compact=compact and packed.get("size",v["size"])<v["size"]-retained
            if path.is_file() and digest(path)==expected:
                pass
            elif use_compact:
                from trajectory_recover import recover
                source=cache/"packed"/str(step)/"pytorch_model.bin"
                packed_url=f"https://huggingface.co/{REPO}/resolve/{revision}/pytorch_model.bin"
                acquire_weights(packed_url,source,packed["lfs"]["sha256"],packed["size"])
                reply=requests.get(url,headers={"Range":"bytes=0-65535"},params={"canonical":"header"},timeout=(40,120))
                reply.raise_for_status()
                if reply.status_code!=206:
                    raise ValueError("Failed to obtain canonical safetensors header")
                recover(source,reply.content,path,expected)
                (path.parent/"transport.json").write_text(json.dumps({"source":"official pytorch_model.bin",
                    "transport_sha256":packed["lfs"]["sha256"],"official_safetensors_sha256":expected},indent=2)+"\n")
            else:
                acquire_weights(url,path,expected,v["size"])
        else:
            acquire(url,path,expected,is_git,reuse/name if reuse else None)
        result["official_files"][name]={"sha256":digest(path),"blob":v["blobId"]}
    print(f"verified step {step} {revision}",flush=True)
    return str(step),result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--reuse-final",type=Path)
    ap.add_argument("--compact",action="store_true",help="Reconstruct byte-identical safetensors through smaller official weights-only archives")
    args=ap.parse_args()
    cache=args.cache
    cache.mkdir(exist_ok=True,parents=True)
    api="https://api.github.com/repos/UniversalDependencies/UD_English-EWT"
    rev=metadata(api+"/commits/r2.15")["sha"]
    filename="en_ewt-ud-train.conllu"
    corpus=metadata(api+"/contents/"+filename,params={"ref":rev})
    acquire(f"https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/{rev}/{filename}",cache/filename,corpus["sha"],True)
    sources={"model":REPO,"corpus":{"file":filename,"release":"r2.15","revision":rev,"sha256":digest(cache/filename),"git_blob":corpus["sha"]}}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        sources["checkpoints"]=dict(pool.map(lambda s:fetch_step(cache,s,args.reuse_final,args.compact),STEPS))
    (cache/"sources.json").write_text(json.dumps(sources,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()

