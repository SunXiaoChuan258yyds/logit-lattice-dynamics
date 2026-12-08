"""Strict manifest for the public study and optional retained, recoverable private inventory."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
NAMES=("PROTOCOL.md","SOURCES.md","THEORY.md","RUN.md","RESULTS.md","order.json","raw-seal.json",
       "ttindall-indexed-seal.json","devvexus-indexed-seal.json","independent-checks.json","row-sizes.csv.gz",
       "census.json","policy-results.json","draw.py","decision.py","input.py","pilot_eval.py","stock.py",
       "indexed.py","validate_stock.py","report.py","independent_checks.py","manifest.py","resume.py","recovery-timing.json")


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()


def check(depot,write):
    entries={p:digest(HERE/p) for p in sorted(NAMES)}
    payload="".join(f"{value}  {name}\n" for name,value in entries.items()).encode("ascii")
    index=HERE/"PUBLIC.sha256"
    if write:index.write_bytes(payload)
    if index.read_bytes()!=payload:raise ValueError("Public evidence differs")
    print("public_entries",len(entries),"manifest_sha256",hashlib.sha256(payload).hexdigest())
    if depot is None:return
    c=json.loads((HERE/"census.json").read_bytes())
    for name,expected in (("lossless.nka",c["full_verify"]["archive_sha256"]),
                          ("lossless.idx",c["index"]["sha256"])):
        if digest(depot/name)!=expected:raise ValueError(name)
    e=depot/"effective.nka"
    if e.exists():
        if digest(e)!=c["effective_verify"]["archive_sha256"]:raise ValueError("effective.nka")
    elif not c["retention"].get("canonical_rebuildable_released"):
        raise FileNotFoundError(e)
    if sorted((depot/"raw-pilot").glob("row-*.bin")):raise ValueError("Verified raw pilot duplicate still present")
    print("native",c["full_verify"]["restored_sha256"],"retained full",c["full_verify"]["archive_sha256"],
          "canonical",c["effective_verify"]["restored_sha256"],"canonical archive",c["effective_verify"]["archive_sha256"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--depot",type=Path)
    args=parser.parse_args()
    check(args.depot,args.write)
