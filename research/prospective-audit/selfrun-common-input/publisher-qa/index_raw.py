"""Inventory the original packet files, model outputs and upstream numerical runtime."""
import json
from pathlib import Path

from inputs import HERE, BASE, WORK, FAMILIES, PUBS, read, save, sha


def item(p):
    return dict(bytes=p.stat().st_size,sha256=sha(p))


def main():
    src=read(HERE/"inputs.json")
    cap=read(HERE/"results.json")
    artifacts={}
    for family in FAMILIES:
        dest=WORK/family
        rows=read(dest/"rows.json")
        assert len(rows["documents"])==48
        for path in sorted(dest.rglob("*")):
            if path.is_file():
                artifacts[path.relative_to(WORK).as_posix()]=item(path)
        for n in ("teacher",*PUBS):
            receipts=cap["families"][family]["receipts"][n]
            assert receipts["first"]["first_logits_sha256"]==artifacts[family+"/"+n+".npy"]["sha256"]
            assert receipts["task"]["gold_logits_sha256"]==artifacts[family+"/"+n+"-gold.npy"]["sha256"]
    for path in [WORK/"dev-v1.1.json",WORK/"evaluate-v1.1.py",WORK/"independent-first.json",*sorted(WORK.glob("*.log"))]:
        artifacts[path.name]=item(path)
    models={}
    for n,v in src["weights"].items():
        fp=BASE/"publisher-transfer/weights"/(n+".gguf")
        models[n]=dict(**item(fp),repo=v["repo"],revision=v["revision"],file=v["file"])
        assert models[n]["sha256"]==v["sha256"] and models[n]["bytes"]==v["bytes"]
    native=BASE/"native-cache"
    runtime={p.relative_to(BASE).as_posix():item(p) for p in sorted((native/"bin").glob("*.dll"))}
    for p in (native/"b13032-release.json",native/"upstream-perplexity.cpp",BASE/"prospective-corpus/qeval-source.py"):
        runtime[p.relative_to(BASE).as_posix()]=item(p)
    save(HERE/"raw-index.json",dict(work_relative_to_checkout="../publisher-qa",artifacts=artifacts,
          model_location="../publisher-transfer/weights",weights=models,runtime=runtime))


if __name__=="__main__":
    main()
