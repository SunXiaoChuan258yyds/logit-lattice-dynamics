"""Check the archived forecasts and, optionally, reconstruct every alternative FP32 row."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from forecast import HERE, ROOT, run, test
from physical import certify, report


def verify(raw=None):
    read = lambda p: json.loads(p.read_bytes())
    expected = read(HERE/"results.json")
    physical = read(HERE/"physical.json")
    with TemporaryDirectory() as temporary:
        dest = Path(temporary)
        test()
        run(1000, dest)
        if read(dest/"results.json") != expected:
            raise ValueError("Recorded forecast intervals differ from the rebuilt values")
        if (dest/"orders.csv").read_bytes() != (HERE/"orders.csv").read_bytes():
            raise ValueError("A per-order interval changed")
        with (dest/"orders.csv").open(encoding="utf8", newline="") as f:
            actual = [int(r["actual"]) for r in csv.DictReader(f) if r["pilot"]=="0" and r["order"]!="0"]
        if actual != read(ROOT/"decision.json")["audit"]["outward"]["random_first"]:
            raise ValueError("Original stopping times differ from the independent market audit")
        source = HERE/"alternative-opened.csv" if raw is None else certify(raw, dest)
        if hashlib.sha256(source.read_bytes()).hexdigest() != physical["alternative_opened_sha256"]:
            raise ValueError("The 1,680 certified alternative observations changed")
        if report(source, dest) != physical:
            raise ValueError("Alternative-teacher stopping times or crossing intervals changed")
    print("Verified 4,004 forecasts, 1,000 archived order costs, and the five-action [8,20] example.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,help="optional q35-market capture to verify five arrays and 168 FP32 witnesses")
    verify(parser.parse_args().raw)
