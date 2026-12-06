"""Check membership, byte counts, CRC and SHA-256 in the complete research handoff."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def verify(path):
    with zipfile.ZipFile(path) as archive:
        receipt = json.loads(archive.read("CONTENTS.json"))
        records = receipt["files"]
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != set(records) | {"CONTENTS.json"}:
            raise ValueError("ZIP members differ from CONTENTS.json")
        for name, expected in records.items():
            digest = hashlib.sha256()
            with archive.open(name) as stream:
                while chunk := stream.read(8 * 1024 * 1024):
                    digest.update(chunk)
            if archive.getinfo(name).file_size != expected["bytes"] or digest.hexdigest() != expected["sha256"]:
                raise ValueError(f"Bad length or digest: {name}")
    print(f"Verified {len(records)} members at {receipt['commit']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    verify(parser.parse_args().archive)
