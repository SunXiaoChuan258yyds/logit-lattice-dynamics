"""One resumable public transfer; verify every HTTP range and the complete LFS checksum."""
import hashlib
import json
import os
from pathlib import Path
import time

import requests

from predict import HERE, HOLD, OID, REPO, ROOT


STORE = ROOT.parent / "native-holdout-whole" / "ttindall"
SOURCE = STORE / "source.native"
PROXY = "http://127.0.0.1:10808"


def info():
    obj = json.loads((HOLD/"roster.json").read_bytes())
    def visit(x):
        if isinstance(x, dict):
            if x.get("sha256") == OID and "url" in x:
                yield x
            else:
                for value in x.values():
                    yield from visit(value)
        elif isinstance(x, list):
            for value in x:
                yield from visit(value)
    return next(visit(obj))


def message(event, **fields):
    STORE.mkdir(parents=True,exist_ok=True)
    record = dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),event=event,**fields)
    with (STORE/"progress.ndjson").open("ab") as f:
        f.write((json.dumps(record,separators=(",",":"))+"\n").encode())
    print(json.dumps(record,separators=(",",":")),flush=True)


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):
            h.update(b)
    return h.hexdigest()


def fetch():
    obj=info()
    assert obj["size"] == 12664728820 and obj["sha256"] == OID
    STORE.mkdir(parents=True,exist_ok=True)
    if SOURCE.exists():
        if SOURCE.stat().st_size != obj["size"] or digest(SOURCE) != OID:
            raise ValueError("Existing complete source does not match the published object")
        return
    path=STORE/"source.download.part"
    pos=path.stat().st_size if path.exists() else 0
    if pos > obj["size"]:
        raise ValueError("Partial file exceeds pinned source size")
    session=requests.Session()
    session.trust_env=False
    session.proxies={"https":PROXY,"http":PROXY}
    started=time.perf_counter()
    message("download_start",resume=pos,total=obj["size"])
    with path.open("ab",buffering=0) as f:
        failures=0
        while pos < obj["size"]:
            end=min(obj["size"],pos+(32<<20))-1
            first=pos
            try:
                url=obj["url"]+f"?range={pos}-{end}&attempt={failures}"
                with session.get(url,headers={"Range":f"bytes={pos}-{end}","Accept-Encoding":"identity"},
                                 stream=True,timeout=(25,100)) as response:
                    if response.status_code!=206 or response.headers.get("Content-Range")!=f"bytes {pos}-{end}/{obj['size']}":
                        raise IOError(f"HTTP {response.status_code}, Content-Range {response.headers.get('Content-Range')}")
                    for block in response.iter_content(1<<20):
                        if pos+len(block)>end+1:
                            raise ValueError("Server exceeded requested interval")
                        f.write(block)
                        pos+=len(block)
                    if pos != end+1:
                        raise IOError("Incomplete HTTP interval")
                failures=0
                message("range",start=first,end=pos-1,downloaded=pos,total=obj["size"])
            except (requests.RequestException,OSError) as exc:
                failures=0 if pos>first else failures+1
                message("retry",at=pos,failures=failures,exception=type(exc).__name__,
                        detail=str(exc).split("?")[0][:220])
                if failures>=12:
                    raise RuntimeError(f"12 consecutive requests made no progress at {pos}") from exc
                time.sleep(min(60,2**min(5,failures)))
        os.fsync(f.fileno())
    got=digest(path)
    if got!=OID:
        raise ValueError(f"Complete downloaded object SHA mismatch {got}")
    path.rename(SOURCE)
    message("original_verified",bytes=pos,sha256=got,download_seconds=time.perf_counter()-started)


if __name__=="__main__":
    fetch()
