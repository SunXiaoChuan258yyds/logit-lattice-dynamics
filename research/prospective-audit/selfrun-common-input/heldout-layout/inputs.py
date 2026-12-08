"""Freeze two public source panels. Text bodies and API replies stay outside Git."""
import concurrent.futures
import hashlib
import inspect
import json
from pathlib import Path
import platform
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
STUDY = HERE.parent
WORK = ROOT.parent / "selfrun-common-input" / "heldout-layout"
FAMILIES = {"lfm350": (16, 65536), "smol360": (32, 49152)}
REG = "6c0b9a0fe93b2f5a3d9941bb8b776c0cfd60b471"


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    raw = (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        if raw != path.read_bytes():
            raise ValueError("Conflicting result: " + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(raw)


def read(path):
    return json.loads(path.read_bytes())


def binding(path, rev):
    import subprocess
    rel = path.resolve().relative_to(ROOT).as_posix()
    blob = subprocess.check_output(["git", "-C", str(ROOT), "show", rev + ":" + rel])
    if blob.replace(b"\r\n", b"\n") != path.read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError("Wrong frozen file: " + rel)
    subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", rev, "HEAD"], check=True)


def source_rfc(number):
    import requests
    path = WORK / ("rfc" + str(number) + ".json")
    url = f"https://datatracker.ietf.org/api/v1/doc/document/rfc{number}/"
    if not path.exists():
        for attempt in range(4):
            try:
                response = requests.get(url, timeout=(18, 35))
                response.raise_for_status()
                js = response.json()
                assert js["name"] == f"rfc{number}" and js["abstract"].strip()
                save(path, js)
                break
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise
                time.sleep(1 + attempt)
    return (f"rfc{number}", url, read(path)["abstract"])


def main():
    import bisect, difflib, functools, heapq, statistics, textwrap
    binding(HERE/"PROTOCOL.md", REG)
    assert platform.python_version() == "3.10.10"
    funcs = (("bisect",bisect.bisect_left),("difflib",difflib.SequenceMatcher),("statistics",statistics.median),
             ("functools",functools.lru_cache),("textwrap",textwrap.fill),("heapq",heapq.merge))
    cp = [(mod+"."+fun.__name__,"https://docs.python.org/3.10/library/"+mod+".html#"+mod+"."+fun.__name__,inspect.getdoc(fun))
          for mod,fun in funcs]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        rf = list(pool.map(source_rfc, (1951, 3629, 4180, 4648, 8259, 8949)))
    docs, entries = [], []
    for i,(name,url,body) in enumerate(cp+rf, 1):
        txt = " ".join(body.split()[:64])
        assert len(txt.split()) >= 4
        doc = f"doc{i:02d}"
        docs.append(dict(id=doc, text=txt))
        entries.append(dict(id=doc, panel="python" if i<=6 else "rfc", source=name, url=url,
                            normalized_excerpt_sha256=hashlib.sha256(txt.encode()).hexdigest(),
                            source_text_sha256=hashlib.sha256(body.encode()).hexdigest(),words=len(txt.split())))
    assert len({x["text"] for x in docs}) == 12
    for path in (STUDY/"documents.json",STUDY/"natural/panel1/documents.json",STUDY/"natural/panel2/documents.json",STUDY/"publisher-qa/inputs.json"):
        if path.is_file():
            def strings(obj):
                if isinstance(obj, str):
                    yield " ".join(obj.split())
                elif isinstance(obj, (dict, list)):
                    for value in (obj.values() if isinstance(obj, dict) else obj):
                        yield from strings(value)
            old = "\n".join(strings(read(path)))
            assert all(x["text"] not in old for x in docs)
    save(WORK/"documents.json",docs)
    save(HERE/"inputs.json",dict(registration=REG,python=platform.python_version(),sources=entries,
                                documents_sha256=sha(WORK/"documents.json")))


if __name__ == "__main__":
    main()
