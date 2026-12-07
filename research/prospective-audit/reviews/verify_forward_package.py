"""Run from the extracted review packet. Python 3.10+; the historical replays also need NumPy."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from zipfile import ZipFile

def main():
    root=Path(__file__).resolve().parent
    cli=argparse.ArgumentParser()
    cli.add_argument("--current-only",action="store_true")
    args=cli.parse_args()
    m=json.loads((root/"MANIFEST.json").read_bytes())
    for name,expected in m["files"].items():
        data=(root/name).read_bytes()
        if hashlib.sha256(data).hexdigest()!=expected:
            raise ValueError(f"Hash mismatch: {name}")
    assert m["files"]["paper/main.pdf"]==m["paper_sha256"]
    print(f"Verified {len(m['files'])} files at {m['source_commit']}",flush=True)
    subprocess.run([sys.executable,"-B",str(root/"research/prospective-audit/reachability-followup/check_receipts.py")],cwd=root,check=True)
    if not args.current_only:
        with tempfile.TemporaryDirectory() as temporary:
            dest=Path(temporary).resolve()
            with ZipFile(root/"previous-reviewed-package.zip") as old:
                for name in old.namelist():
                    if not (dest/name).resolve().is_relative_to(dest):
                        raise ValueError(name)
                old.extractall(dest)
            subprocess.run([sys.executable,"-B",str(dest/"verify_package.py")],cwd=dest,check=True)
    print("Review packet checks passed.")

if __name__=="__main__":
    main()
