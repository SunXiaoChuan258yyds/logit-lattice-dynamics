"""Recover pinned public records, exact byte ranges and six original-menu candidates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import time
from types import SimpleNamespace

import requests

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "experiments/rank_native_api.py").is_file())
RAW = ROOT.parent / "public-bpw-replay"
HUB = "https://huggingface.co"
OWNER = "eaddario/Qwen3.5-4B-GGUF"
REV = "f2fa3acba8fd6dafdf49195117753b1eb789bd29"
EXTERNAL = {
    "bartowski": ("bartowski/Qwen_Qwen3.5-4B-GGUF", "46c186957c9958ec509a674dbb1326fff49f042b",
                  "Qwen_Qwen3.5-4B-Q4_K_M.gguf"),
    "unsloth": ("unsloth/Qwen3.5-4B-GGUF", "e87f176479d0855a907a41277aca2f8ee7a09523",
                "Qwen3.5-4B-Q4_K_M.gguf"),
}
OWN = {k: (OWNER, REV, "Qwen3.5-4B-" + v + ".gguf") for k, v in
       [("target", "Q4_K"), ("naive", "Q4_K_M-naive"), ("target-B", "Q4_K-B"), ("target-U", "Q4_K-U")]}
PAIRS = [("target", "naive"), ("target-B", "bartowski"), ("target-U", "unsloth")]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing {path} differs")
    else:
        path.write_bytes(data)


def save(path, obj):
    write(path, (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def load(path):
    return json.loads(path.read_bytes())


def session(proxy):
    s = requests.Session()
    if proxy:
        s.proxies = {"https": proxy}
        s.trust_env = False
    return s


def get(url, proxy):
    r = session(proxy).get(url, timeout=(20, 40))
    r.raise_for_status()
    return r.content


def metadata(proxy):
    names = {**OWN, **EXTERNAL, "native": (OWNER, REV, "logits/Qwen3.5-4B.logits")}
    objects, indices = {}, {}
    for name, (repo, rev, filename) in names.items():
        if (repo, rev) not in indices:
            hub = json.loads(get(f"{HUB}/api/models/{repo}/revision/{rev}?blobs=true", proxy))
            assert hub["sha"] == rev
            indices[repo, rev] = {f["rfilename"]: f for f in hub["siblings"]}
        f = indices[repo, rev][filename]
        objects[name] = dict(repo=repo, revision=rev, filename=filename, size=f["size"],
                             sha256=f["lfs"]["sha256"], url=f"{HUB}/{repo}/resolve/{rev}/{filename}")
    records = {}
    for filename in ["README.md"] + ["scores/Qwen3.5-4B-" + n + ".ppx" for n in
            ("q4_k", "q4_k_m", "q4_k-b", "q4_k_m-bartowski", "q4_k-u", "q4_k_m-unsloth")]:
        url = f"{HUB}/{OWNER}/raw/{REV}/{filename}"
        data = get(url, proxy)
        write(RAW / "records" / filename, data)
        records[filename] = dict(url=url, bytes=len(data), sha256=sha(data))
        if filename.endswith(".ppx"):
            records[filename]["metrics"] = [line.strip() for line in data.decode().splitlines()
                if line.startswith(("Mean PPL(Q) ", "Mean    KLD:", "Cor(ln(PPL", "print_info: file size"))]
    save(HERE / "objects.json", dict(objects=objects, records=records, pairs=PAIRS))


def part(obj, first, last, proxy):
    for attempt in range(5):
        try:
            url = obj["url"] + f"?range={first}-{last}&attempt={attempt}"
            with session(proxy).get(url, headers={"Range":f"bytes={first}-{last}", "Accept-Encoding":"identity"},
                                    stream=True, timeout=(20, 80)) as r:
                if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {first}-{last}/{obj['size']}":
                    raise IOError(f"Invalid HTTP range {r.status_code} {r.headers.get('Content-Range')}")
                data = r.content
                if len(data) != last - first + 1:
                    raise IOError("Short range")
                return data
        except (OSError, requests.RequestException):
            if attempt == 4:
                raise
            time.sleep(1 + attempt)


def choose(key, values, count):
    return sorted(values, key=lambda i: (sha(f"eaddario-public-cache-v1/{key}/{i}".encode()), i))[:count]


def ranges(proxy):
    obj = load(HERE / "objects.json")["objects"]["native"]
    header = part(obj, 0, 19, proxy)
    magic, ctx, v, nc = struct.unpack("<8siii", header)
    assert (magic, ctx, v, nc) == (b"_logits_", 768, 248320, 386)
    positions = ctx - ctx//2 - 1
    width = 8 + 4 * ((v + 1)//2)
    offset = 20 + 4 * nc * ctx
    assert offset + nc * positions * width == obj["size"]
    head = part(obj, 0, offset - 1, proxy)
    assert head[:20] == header
    write(RAW / "header.bin", head)
    chosen = choose("chunk", range(nc), 16)
    rows = {i: sorted(choose(f"row/{i}", range(ctx//2, ctx-1), 4)) for i in chosen}
    jobs = []
    for i in chosen:
        if i == chosen[0]:
            for j in range(ctx//2, ctx-1, 12):
                jobs.append((i,j,min(j+12,ctx-1)))
        else:
            jobs.extend((i,j,j+1) for j in rows[i])
    def retrieve(job):
        i,j,k = job
        beg = offset + (i*positions + j-ctx//2)*width
        end = beg + (k-j)*width - 1
        filename = f"chunk{i:03d}-{j:03d}-{k:03d}.bin"
        path = RAW / "ranges" / filename
        start = time.perf_counter()
        cached = path.is_file()
        if cached:
            data = path.read_bytes()
        else:
            data = part(obj, beg, end, proxy)
            write(path, data)
        assert len(data) == end-beg+1
        return (dict(chunk=i, first=j, stop=k, file=filename, bytes=len(data), sha256=sha(data),
                     range_first=beg, range_last=end), dict(file=filename, cached=cached, seconds=time.perf_counter()-start))
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(retrieve, jobs))
    save(HERE/"ranges.json", dict(native_hub_sha256=obj["sha256"], header_sha256=sha(head), header_bytes=len(head),
        context=ctx, vocabulary=v, total_chunks=nc, row_bytes=width, chunks=chosen, sample=rows, entire_chunk=chosen[0],
        segments=[x for x,_ in results]))
    receipt=RAW/"first-range-timings.json"
    if not receipt.exists():
        save(receipt, [x for _,x in results])
    print(len(jobs), "segments",sum(x["bytes"] for x,_ in results),"bytes",flush=True)


def weights(proxy):
    spec = importlib.util.spec_from_file_location("range_acquire", ROOT/"research/prospective-audit/assets/prepare_assets.py")
    dl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl)
    dl.HERE, dl.args = RAW, SimpleNamespace(proxy=proxy)
    objects = load(HERE/"objects.json")["objects"]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(dl.acquire, (objects[n] for pair in PAIRS for n in pair)))


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage", choices=["metadata", "ranges", "weights"])
    ap.add_argument("--proxy")
    args=ap.parse_args()
    {"metadata":metadata, "ranges":ranges, "weights":weights}[args.stage](args.proxy)
