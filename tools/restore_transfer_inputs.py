"""Prepare the optional native replay paths in a fully extracted private research ZIP."""
import argparse
from pathlib import Path, PurePosixPath
import hashlib
import json
import os
import shutil
import zipfile


def digest(stream):
    h=hashlib.sha256()
    for buf in iter(lambda:stream.read(4<<20),b""):
        h.update(buf)
    return h.digest()


def install_member(archive, item, dest):
    if dest.is_file():
        with dest.open("rb") as have, archive.open(item) as expect:
            if digest(have)!=digest(expect):
                raise ValueError("Existing file has different bytes: "+str(dest))
        return
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("xb") as w, archive.open(item) as r:
        shutil.copyfileobj(r,w,4<<20)


def prepare(root):
    aliases=json.loads((root/"large-weights.json").read_bytes())
    for src,dst in aliases.items():
        if src==dst:continue
        sibling,original=root/src,root/dst
        if sibling.is_file():
            with sibling.open("rb") as a, original.open("rb") as b:
                if digest(a)!=digest(b):raise ValueError(src)
        else:
            sibling.parent.mkdir(parents=True,exist_ok=True)
            try:os.link(original,sibling)
            except OSError:shutil.copyfile(original,sibling)
    for backend in ("cpu","vulkan"):
        folder=root/"build/lfm-transfer"
        with zipfile.ZipFile(folder/f"llama-b13032-bin-win-{backend}-x64.zip") as z:
            for item in z.infolist():
                name=PurePosixPath(item.filename).name
                if name.lower().endswith((".dll",".exe")):
                    install_member(z,item,folder/(backend+"-bin")/name)
    old=root/"earlier-release/ranking-research.zip"
    with zipfile.ZipFile(old) as z:
        for item in z.infolist():
            name=PurePosixPath(item.filename)
            if item.is_dir() or ".." in name.parts:continue
            if len(name.parts)>3 and name.parts[:3]==("project","build","native-ranking"):
                install_member(z,item,root.joinpath(*name.parts[1:]))
    print("Prepared CPU weight aliases, native libraries and SmolLM baseline inputs in",root)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.cwd())
    a=p.parse_args()
    prepare(a.root.resolve())
