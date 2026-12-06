"""Retrieve and independently check the disjoint Qwen validation for total-byte tail allocation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from rank_public_transfer import (BLOCK_ROWS, ROOT, SOURCES, VALID, WIDTH, blocks,
                                  csv_out, dense_kls, get_range, load_metadata, sha)

LOCK = "188e983da66acf72b9ba4a3ede800749153d0e79"


def held_blocks():
    previous = {(case, start // BLOCK_ROWS) for case, _, _, start in blocks()}
    selected = []
    for case in range(10):
        for half in range(2):
            eligible = (b for b in range(128*half, 128*(half+1)) if (case, b) not in previous)
            block = min(eligible, key=lambda b: sha(f"transfer-variable-rate-v1:{case}:{b}".encode("ascii")))
            selected.append((case, half, block, 8*block))
    if len(previous) != 80 or len(set(selected)) != 20:
        raise ValueError("incorrect panel membership")
    return selected


def teacher_rows(cache):
    for case, half, block, start in held_blocks():
        path=cache/"ranges"/f"case{case}-stratum{half}-block{block}-teacher.f32"
        if path.stat().st_size != BLOCK_ROWS*WIDTH*4:
            raise ValueError(path)
        teacher=np.memmap(path,dtype="<f4",mode="r",shape=(8,WIDTH))[:,:VALID]
        for i in range(BLOCK_ROWS):
            pos=start+i
            yield dict(doc=case,position=pos,physical=2048*case+pos),teacher[i]


def rows(cache):
    for case, half, block, start in held_blocks():
        chunk = []
        for source in SOURCES:
            path = cache / "ranges" / f"case{case}-stratum{half}-block{block}-{source}.f32"
            if path.stat().st_size != BLOCK_ROWS * WIDTH * 4:
                raise ValueError(path)
            chunk.append(np.memmap(path, dtype="<f4", mode="r", shape=(8, WIDTH))[:, :VALID])
        for i in range(BLOCK_ROWS):
            pos = start + i
            yield dict(doc=case, position=pos, physical=2048*case+pos), chunk[0][i], np.stack([chunk[1][i],chunk[2][i]]), None


def run(cache, original, out, hub, workers):
    (cache/"ranges").mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    manifest = load_metadata(original,hub)
    jobs = [(*spec, source) for spec in held_blocks() for source in SOURCES]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        records = list(executor.map(lambda spec: get_range(cache,hub,manifest,spec), jobs))
    prior = out/"ranges.csv"
    if prior.exists():
        with prior.open(encoding="utf8",newline="") as f:
            if list(csv.DictReader(f)) != [{k:str(v) for k,v in r.items()} for r in records]:
                raise ValueError("local source bytes differ from frozen range records")
    else:
        csv_out(prior,records)
    targets=[]
    for label in ("xe","td"):
        filename=f"results/kl-wiki2-{label}.json"
        raw=(original/"publisher"/filename).read_bytes()
        if sha(raw)!=manifest[filename]["sha256"]:
            raise ValueError(filename)
        targets.append({c["id"]:c for c in json.loads(raw)["cases"]})
    errors=[]
    for meta,teacher,candidates,_ in rows(cache):
        loss=dense_kls(teacher,*candidates)
        c,pos=meta["doc"],meta["position"]
        published=[t[f"wiki2_r{c}"]["position_kld"][pos] for t in targets]
        errors.append(dict(case=c,position=pos,A=loss[0],B=loss[1],published_A=published[0],published_B=published[1]))
    maximum=max(abs(r[k]-r["published_"+k]) for r in errors for k in ("A","B"))
    if len(errors)!=160 or maximum>1e-12: raise ValueError((len(errors),maximum))
    csv_out(out/"dense.csv",errors)
    receipt=dict(protocol=LOCK,blocks=20,rows=160,ranges=len(jobs),bytes=160*3*WIDTH*4,
                 overlaps_with_original_positions=0,max_dense_error=maximum,
                 range_manifest_sha256=hashlib.sha256(prior.read_bytes()).hexdigest())
    (out/"source-verification.json").write_bytes((json.dumps(receipt,indent=2)+"\n").encode())
    print(json.dumps(receipt),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=ROOT/"build/qwen-variable-holdout")
    p.add_argument("--original",type=Path,default=ROOT/"build/qwen-public-transfer")
    p.add_argument("--out",type=Path,default=ROOT/"results/variable-rate-holdout-source")
    p.add_argument("--hub",default="https://huggingface.co")
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    run(a.cache,a.original,a.out,a.hub,a.workers)
