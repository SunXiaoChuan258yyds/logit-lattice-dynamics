"""Migrate a verified prefix and spool at most two complete native chunks at a time."""
import hashlib
import json
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
import shutil

import requests

from acquire_whole import OID, PROXY, STORE, digest, info, message
from predict import ROOT, archive


RAW=STORE/"incoming"
PREFIX=STORE/"native-prefix.bin"
PARTS=STORE/"parts"
CHUNKS=100
RAW_PREFIX=204820
ROWS=255
WIDTH=496648
CHUNK=ROWS*WIDTH
SIZE=RAW_PREFIX+CHUNKS*CHUNK


def commit_json(path,value):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_bytes((json.dumps(value,indent=2,sort_keys=True)+"\n").encode())
    tmp.replace(path)


def ingress(chunk):
    return RAW/f"chunk-{chunk:03d}.ingress.json"


def rawfile(chunk):
    return RAW/f"chunk-{chunk:03d}.raw"


def receipt(chunk,h):
    return dict(chunk=chunk,offset=RAW_PREFIX+chunk*CHUNK,bytes=CHUNK,sha256=h)


def verify_full_fragment(chunk,rec):
    f=PARTS/f"chunk-{chunk:03d}.lossless"
    h=hashlib.sha256()
    with f.open("rb") as stream:
        for j in range(ROWS):
            if j%16==0:
                while (ROOT.parent/"public-bpw-replay/benchmark-active.flag").is_file():
                    time.sleep(2)
            length,=struct.unpack("<I",archive.take(stream,4))
            assert 9<=length<=1+WIDTH
            h.update(archive.decode_packet(archive.take(stream,length),248320))
        assert not stream.read(1)
    if h.hexdigest()!=rec["source_sha256"] or digest(f)!=rec["lossless_packet_sha256"]:
        raise ValueError(f"Lossless fragment restoration failed at {chunk}")
    return h.hexdigest()


def release_chunk(chunk,rec):
    path=rawfile(chunk)
    if not path.exists():
        return
    approved=json.loads(ingress(chunk).read_bytes())
    if (path.parent.resolve()!=RAW.resolve() or path.stat().st_size!=CHUNK
            or digest(path)!=approved["sha256"] or verify_full_fragment(chunk,rec)!=approved["sha256"]):
        raise ValueError(f"Unverified raw duplicate at {chunk}")
    path.unlink()
    message("raw_chunk_released",chunk=chunk,bytes=CHUNK)


def migrate():
    RAW.mkdir(exist_ok=True,parents=True)
    old=STORE/"source.download.part"
    if not old.exists() and PREFIX.exists() and (STORE/"migration.json").exists():
        return
    if not old.exists() or old.stat().st_size<RAW_PREFIX:
        obj=info()
        temp=PREFIX.with_suffix(".part")
        attempt=0
        while True:
            try:
                with temp.open("wb") as f:
                    get_range(obj,0,RAW_PREFIX-1,f,attempt)
                break
            except (requests.RequestException,OSError) as ex:
                attempt+=1
                message("prefix_retry",attempt=attempt,error=type(ex).__name__)
                time.sleep(min(20,attempt+1))
        data=temp.read_bytes()
        dims=archive.layout(data[:20])
        if len(data)!=RAW_PREFIX or (dims.native_size,dims.rows,dims.row_size)!=(SIZE,25500,WIDTH):
            raise ValueError("Fresh source prefix does not match registered layout")
        temp.replace(PREFIX)
        previous=old.read_bytes() if old.exists() else b""
        if not data.startswith(previous):
            raise ValueError("Fresh source differs from partial prefix")
        commit_json(STORE/"migration.json",dict(previous_bytes=len(previous),prefix_sha256=digest(PREFIX),
                    verified_covered_chunks=[],mode="fresh chunked acquisition"))
        if old.exists():
            old.unlink()
        return
    length=old.stat().st_size
    original=hashlib.sha256()
    verified=[]
    with old.open("rb") as f:
        prefix=archive.take(f,RAW_PREFIX)
        dims=archive.layout(prefix[:20])
        assert (dims.native_size,dims.rows,dims.row_size,CHUNK)==(SIZE,25500,WIDTH,126645240)
        original.update(prefix)
        PREFIX.write_bytes(prefix)
        assert PREFIX.read_bytes()==prefix
        for c in range(CHUNKS):
            block=f.read(CHUNK)
            if not block:
                break
            original.update(block)
            sha=hashlib.sha256(block).hexdigest()
            meta=PARTS/f"chunk-{c:03d}.json"
            if meta.exists():
                rec=json.loads(meta.read_bytes())
                if len(block)!=CHUNK or verify_full_fragment(c,rec)!=sha:
                    raise ValueError(f"Writer receipt differs from full source at {c}")
                if digest(PARTS/f"chunk-{c:03d}.effective")!=rec["effective_packet_sha256"]:
                    raise ValueError(f"Effective pack corrupted at {c}")
                verified.append(c)
            else:
                path=rawfile(c) if len(block)==CHUNK else rawfile(c).with_suffix(".part")
                path.write_bytes(block)
                if digest(path)!=sha:
                    raise ValueError("Migration copy identity mismatch")
            if len(block)==CHUNK:
                commit_json(ingress(c),receipt(c,sha))
        assert f.tell()==length and not f.read(1)
    migration=dict(previous_bytes=length,previous_sha256=original.hexdigest(),
                   prefix_sha256=digest(PREFIX),verified_covered_chunks=verified)
    commit_json(STORE/"migration.json",migration)
    if old.parent.resolve()!=STORE.resolve() or old.stat().st_size!=length or digest(old)!=original.hexdigest():
        raise ValueError("Earlier download changed before duplicate release")
    old.unlink()
    message("old_partial_released",bytes=length,covered_lossless_chunks=len(verified))


def get_range(obj,start,stop,f,ordinal):
    mirror=obj["url"].replace("huggingface.co","hf-mirror.com")
    candidates=[(mirror,None),(obj["url"],PROXY),(mirror,PROXY),
                (obj["url"].replace("huggingface.co","hf.co"),PROXY)]
    # The direct public mirror reproduced the prior row SHA during the Hub
    # proxy interruption. Rotate on failure and continue on the working route.
    url,proxy=candidates[ordinal%len(candidates)]
    with requests.Session() as s:
        s.trust_env=False
        if proxy:
            s.proxies={"https":proxy,"http":proxy}
        url+=f"?range={start}-{stop}&try={ordinal}&object={OID[:12]}"
        with s.get(url,headers={"Range":f"bytes={start}-{stop}","Accept-Encoding":"identity"},
                   stream=True,timeout=(15,70)) as r:
            if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {start}-{stop}/{SIZE}":
                raise IOError(f"HTTP {r.status_code} range {r.headers.get('Content-Range')}")
            seen=0
            for block in r.iter_content(1<<20):
                if seen+len(block)>stop-start+1:
                    raise ValueError("Oversized range from server")
                if f.write(block)!=len(block):
                    raise IOError("Short local write")
                seen+=len(block)
            if seen!=stop-start+1:
                raise IOError("HTTP range incomplete")


def fetch():
    migrate()
    obj=info()
    assert obj["sha256"]==OID and obj["size"]==SIZE
    for c in range(CHUNKS):
        proof=ingress(c)
        if proof.exists() and (rawfile(c).exists() or (PARTS/f"chunk-{c:03d}.json").exists()):
            continue
        while len(list(RAW.glob("*.raw")))>=2:
            time.sleep(3)
        path=rawfile(c).with_suffix(".part")
        start=RAW_PREFIX+c*CHUNK
        with path.open("ab",buffering=0) as f, ThreadPoolExecutor(max_workers=4) as pool:
            while f.tell()<CHUNK:
                offsets=range(start+f.tell(),min(start+CHUNK,start+f.tell()+(64<<20)),16<<20)
                jobs=[pool.submit(fetch_piece,obj,c,first,min(first+(16<<20),start+CHUNK)-1)
                      for first in offsets]
                for job in jobs:
                    piece,first,end=job.result()
                    assert start+f.tell()==first and piece.stat().st_size==end-first+1
                    with piece.open("rb") as incoming:
                        shutil.copyfileobj(incoming,f,1<<20)
                    assert start+f.tell()==end+1
                    os.fsync(f.fileno())
                    piece.unlink()
                    message("range",start=first,end=end,downloaded=end+1,total=SIZE,sockets=4)
            os.fsync(f.fileno())
        if path.stat().st_size!=CHUNK:
            raise ValueError("Bad raw chunk size")
        item=receipt(c,digest(path))
        commit_json(proof,item)
        path.replace(rawfile(c))
        message("ingress_chunk",chunk=c,downloaded=RAW_PREFIX+(c+1)*CHUNK,total=SIZE)
    records=[json.loads(ingress(i).read_bytes()) for i in range(CHUNKS)]
    assert all(r["bytes"]==CHUNK and r["offset"]==RAW_PREFIX+r["chunk"]*CHUNK for r in records)
    commit_json(STORE/"ingress-complete.json",dict(bytes=SIZE,prefix_sha256=digest(PREFIX),chunks=records))
    message("ingress_complete",bytes=SIZE,chunks=len(records))


def fetch_piece(obj,chunk,first,end):
    """A piece resumes only after its exact source range and total were matched."""
    piece=RAW/f"chunk-{chunk:03d}.range-{first}-{end}"
    fail=0
    with piece.open("ab",buffering=0) as f:
        if f.tell()>end-first+1:
            raise ValueError("Oversized local range")
        while first+f.tell()<=end:
            try:
                get_range(obj,first+f.tell(),end,f,fail)
            except (OSError,requests.RequestException) as ex:
                fail+=1
                message("spool_retry",chunk=chunk,at=first+f.tell(),attempt=fail,
                        error=type(ex).__name__,detail=str(ex).split("?")[0][:150])
                time.sleep(min(20,fail+1))
        os.fsync(f.fileno())
    return piece,first,end


if __name__=="__main__":
    fetch()
