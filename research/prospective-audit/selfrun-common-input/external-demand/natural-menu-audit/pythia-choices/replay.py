"""Recompute all menu statistics offline from directed KL. Requires NumPy."""
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
LEDGER_SHA256 = "6359b7906a7cab92d75463aaef38ac0886b19da008dabb4858d1a960d0a17a74"
OFFLINE = """
import runpy, sys
def block_network(event, args):
    if event.startswith("socket."):
        raise RuntimeError("Network unavailable in offline replay: " + event)
sys.addaudithook(block_network)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def ledger():
    path = ROOT / "losses.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == LEDGER_SHA256
    with np.load(path, allow_pickle=False) as bundle:
        assert set(bundle.files) == {"loss","subject","row"}
        loss, names, rows = bundle["loss"], bundle["subject"], bundle["row"]
    assert loss.shape == (13002,8,8) and loss.dtype == np.float64 and np.isfinite(loss).all()
    assert loss.min() >= -1e-12 and np.count_nonzero(loss.diagonal(axis1=1,axis2=2)) == 0
    assert names.shape == rows.shape == (13002,) and len(set(names)) == 57
    assert len(set(zip(names,rows))) == len(rows) and np.all(rows >= 0)
    return loss.size


def compare_json(ref, new):
    left, right = (json.loads(p.read_text(encoding="utf-8")) for p in (ref,new))
    if ref.name == "known-teacher-results.json":
        # The original run used the upstream four-score array; this replay reads the derived KL ledger.
        for side in (left,right):
            if "source_aligned_compressed_bytes" in side["cost"]:
                assert side["cost"].pop("source_aligned_compressed_bytes") == 815807
            else:
                assert side["cost"].pop("derived_ledger_bytes") == (ROOT/"losses.npz").stat().st_size
            for k in ("compute_wall_s","cpu_s"):
                assert side["cost"].pop(k) >= 0
    # Original named witnesses are independently high-precision checked in verify.py.
    # Allow platform-level roundoff in reported binary64 scalars only.
    def compare(a, b, path):
        if type(a) is not type(b):
            raise ValueError(f"Different data types at {path}")
        if isinstance(a, dict):
            assert a.keys() == b.keys(), path
            for k in a:
                compare(a[k],b[k],path+"/"+str(k))
        elif isinstance(a, list):
            assert len(a) == len(b), path
            for i,(x,y) in enumerate(zip(a,b)):
                compare(x,y,path+"/"+str(i))
        elif isinstance(a,float):
            assert abs(a-b) <= 1e-12, (path,a,b)
        elif ref.name == "verified.json" and isinstance(a,str) and a != b:
            try:
                assert abs(Decimal(a)-Decimal(b)) <= Decimal("1e-12"), path
            except InvalidOperation:
                raise AssertionError((path,a,b))
        else:
            assert a == b, (path,a,b)
    compare(left,right,ref.name)


def main():
    start = time.perf_counter()
    count = ledger()
    sources = ["PROTOCOL.md","losses.npz","witness.json","fetch.py","analyze.py",
               "check_counts.py","known_teacher.py","verify.py","witness.py"]
    runs = [("analyze.py",),("check_counts.py",),("known_teacher.py",),("verify.py","--from-ledger"),("witness.py",)]
    with tempfile.TemporaryDirectory(prefix=".replay-",dir=ROOT) as temp:
        work = Path(temp)
        for source in sources:
            shutil.copyfile(ROOT/source,work/source)
        for run in runs:
            subprocess.run([sys.executable,"-B","-c",OFFLINE,*run],cwd=work,check=True)
        for output in ("results.json","count-check.json","known-teacher-results.json"):
            compare_json(ROOT/output,work/output)
        compare_json(ROOT/"verified.json",work/"derived-verified.json")
        assert (ROOT/"fixed-witnesses.csv").read_text() == (work/"fixed-witnesses.csv").read_text()
    print(f"Offline replay passed for {count:,} derived binary64 KL entries. Ledger SHA-256 {LEDGER_SHA256}.")
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, elapsed {time.perf_counter()-start:.2f} seconds.")


if __name__ == "__main__":
    main()
