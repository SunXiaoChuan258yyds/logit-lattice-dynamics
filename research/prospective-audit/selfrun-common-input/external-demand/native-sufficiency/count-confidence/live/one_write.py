"""Materialize the registered first OS-random write from the archived native chunk."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from encode import encode
from archive import restore
from runtime import oracle


def main():
    destination = HERE/"first.qcert"
    if destination.exists():
        raise SystemExit("The registered first write already exists. Use buyer.py to replay it.")
    original = oracle.ROOT.parent/"native-archive-validation/lossless.nka"
    compressed_sha = hashlib.sha256(original.read_bytes()).hexdigest()
    roundtrip = json.loads((original.parent/"roundtrip.json").read_bytes())["lossless"]
    if compressed_sha != roundtrip["archive_sha256"]:
        raise ValueError("Lossless archive differs from the official chunk receipt")
    with tempfile.TemporaryDirectory(dir=original.parent) as temporary:
        raw = Path(temporary)/"source.kld"
        restored = restore(original, raw)
        if restored["restored_sha256"] != roundtrip["native_sha256"]:
            raise ValueError("Restored source differs")
        receipt = encode(raw, destination, roundtrip["native_sha256"])
    if hashlib.sha256(destination.read_bytes()).hexdigest() != receipt["sha256"]:
        raise ValueError("First write readback differs")
    receipt.update(registration="9c60527", compressed_source_sha256=compressed_sha)
    (HERE/"write.json").write_bytes((json.dumps(receipt, indent=2)+"\n").encode())
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
