"""Build one self-contained ZIP containing the research volumes and the large public source files."""
import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import zipfile

from restore_external_inputs import checksum, inventory, source_chunks

CHUNK=8<<20
RESERVE=128<<20


def compressible(name):
    return name.startswith("public-upstream/qwen38/") and name.endswith(".f32")


def file_chunks(path):
    with path.open("rb") as f:
        yield from iter(lambda:f.read(CHUNK),b"")


def volume_chunks(directory,receipt):
    for part in receipt["volumes"]:
        path=directory/part["name"]
        if path.stat().st_size!=part["bytes"]:
            raise ValueError(f"Missing or incomplete volume {path}")
        digest=hashlib.sha256()
        for chunk in file_chunks(path):
            digest.update(chunk)
            yield chunk
        if digest.hexdigest()!=part["sha256"]:
            raise ValueError(f"Volume digest mismatch {path}")


def rollback(temp,journal):
    record=json.loads(journal.read_bytes())
    with temp.open("r+b") as f:
        f.seek(record["offset"])
        f.truncate()
        f.write(base64.b64decode(record["central"]))
        f.flush()
        os.fsync(f.fileno())
    journal.unlink()


def assemble(target,entries):
    """Commit one checked member at a time; restore the previous directory after interruption."""
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_suffix(target.suffix+".partial")
    journal=temp.with_suffix(".journal.json")
    if journal.exists():
        rollback(temp,journal)
    if not temp.exists():
        with zipfile.ZipFile(temp,"x",allowZip64=True):
            pass
    expected={name:(size,sha) for name,size,sha,_ in entries}
    with zipfile.ZipFile(temp) as z:
        names=set(z.namelist())
        if not names<=expected.keys() or len(names)!=len(z.namelist()):
            raise ValueError("Partial file does not match this release")
        for name in names:
            h=hashlib.sha256()
            with z.open(name) as f:
                for part in iter(lambda:f.read(CHUNK),b""):
                    h.update(part)
            if z.getinfo(name).file_size!=expected[name][0] or h.hexdigest()!=expected[name][1]:
                raise ValueError(f"Existing ZIP member changed: {name}")
    # The three source streams have different entropy. Estimate startup space
    # from public archived blocks, while allowing compression to beat a
    # worst-case raw-byte estimate. The live guard preserves the last completed member.
    def allowance(name,size):
        if not compressible(name):
            return size
        fraction=.94 if "/candidate-xestrata/" in name else .66
        return math.ceil(fraction*size)
    estimated=sum(allowance(name,size) for name,size,_,_ in entries if name not in names)
    if shutil.disk_usage(target.parent).free < estimated+RESERVE:
        raise OSError(f"Estimated {estimated+RESERVE:,} additional bytes required for this release")
    for name,size,sha,stream in entries:
        if name in names:
            continue
        # Opening a ZIP for append overwrites only the previous central directory.
        # Journal that small tail so completed multi-GB members survive a network or power loss.
        with zipfile.ZipFile(temp) as z:
            offset=z.start_dir
        with temp.open("rb") as f:
            f.seek(offset)
            central=f.read()
        staging=journal.with_suffix(".tmp")
        staging.write_text(json.dumps(dict(offset=offset,central=base64.b64encode(central).decode("ascii"))),encoding="utf8")
        os.replace(staging,journal)
        try:
            codec=zipfile.ZIP_DEFLATED if compressible(name) else zipfile.ZIP_STORED
            with zipfile.ZipFile(temp,"a",allowZip64=True,compression=codec,compresslevel=1) as z:
                h=hashlib.sha256()
                total=0
                with z.open(name,"w",force_zip64=True) as member:
                    for chunk in stream():
                        if shutil.disk_usage(target.parent).free < len(chunk)+RESERVE:
                            raise OSError("Insufficient live space; completed members will be preserved")
                        h.update(chunk)
                        total+=len(chunk)
                        member.write(chunk)
                if total!=size or h.hexdigest()!=sha:
                    raise ValueError(f"Input did not match the fixed digest: {name}")
            with temp.open("r+b") as f:
                os.fsync(f.fileno())
        except BaseException:
            rollback(temp,journal)
            raise
        journal.unlink()
        print(name,size,sha,flush=True)
    with zipfile.ZipFile(temp) as z:
        if set(z.namelist())!=expected.keys() or z.testzip() is not None:
            raise ValueError("Complete ZIP verification failed")
    digest=checksum(temp)
    os.rename(temp,target)
    target.with_suffix(target.suffix+".sha256").write_text(digest+"  "+target.name+"\n",encoding="ascii")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--delivery",type=Path,required=True,help="folder containing the verified numbered volumes")
    p.add_argument("--out",type=Path,required=True,help="new ZIP on a sufficiently large volume")
    p.add_argument("--hub",default="https://huggingface.co")
    a=p.parse_args()
    rec=json.loads((a.delivery/"分卷验收.json").read_bytes())
    entries=[("research/full-research.zip",rec["whole_stream_bytes"],rec["whole_stream_sha256"],lambda:volume_chunks(a.delivery,rec))]
    for n in ("main.pdf","companion.pdf","中文摘要.pdf"):
        f=a.delivery/n
        entries.append((n,f.stat().st_size,checksum(f),lambda f=f:file_chunks(f)))
    for name,url,size,sha in inventory():
        entries.append(("public-upstream/"+name,size,sha,lambda url=url,size=size:source_chunks(url,size,a.hub.rstrip("/"))))
    manifest="".join(f"{sha}  {name}\n" for name,_,sha,_ in entries).encode("utf8")
    entries.append(("SHA256SUMS.txt",len(manifest),hashlib.sha256(manifest).hexdigest(),lambda:iter([manifest])))
    assemble(a.out,entries)


if __name__=="__main__":
    main()
