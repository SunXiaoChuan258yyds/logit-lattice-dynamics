"""Open only the first buyer message and the registered candidate files."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from reader import AuditedInputs, CROSS, PAIRS, RAW, kernel, native_array_pair


def main():
    record = HERE/"first.qcert"
    allowed = AuditedInputs()
    allowed.allowed = {record.resolve()}
    result = {}
    receipts = {}
    with tempfile.TemporaryDirectory() as tmp, kernel() as (_, norm, _):
        manifests = {}
        for name in (name for pair in PAIRS for name in pair):
            original = CROSS/"forwards"/(name+".json")
            allowed.allowed.add(original.resolve())
            source = json.loads(original.read_bytes())
            matches = [item.copy() for item in source["arrays"] if item["chunk"] == 147]
            if len(matches) != 1 or matches[0]["positions"] != list(range(384, 767)):
                raise ValueError("The original 383 positions did not match the protocol")
            item = matches[0]
            item["chunk"] = 0
            array = RAW/"candidate-rows"/name/item["file"]
            allowed.allowed.add(array.resolve())
            alias = Path(tmp)/(name+".json")
            alias.write_text(json.dumps({"arrays": [item]}), encoding="utf8")
            manifests[name] = alias, array.parent
            receipts[name] = {"original_chunk": 147, "standalone_chunk": 0,
                              "array_sha256": item["sha256"], "positions": [384, 766]}
        for first, second in PAIRS:
            result[first+"/"+second] = native_array_pair(
                record, *manifests[first], *manifests[second], norm)
    audited = allowed.record()
    if len(audited) != 13:
        raise RuntimeError(f"Unexpected persistent study inputs: {audited}")
    out = {"registration": "9c60527", "message_commit": "12bcf3e",
           "archive_sha256": hashlib.sha256(record.read_bytes()).hexdigest(),
           "family": 14, "center": "vocabulary_mean", "audited_study_inputs": audited,
           "candidate_bindings": receipts, "pairs": result}
    encoded = (json.dumps(out, indent=2)+"\n").encode()
    path = HERE/"buyer.json"
    if path.exists() and path.read_bytes() != encoded:
        raise RuntimeError("Buyer output differs from the frozen replay")
    if not path.exists():
        path.write_bytes(encoded)
    for name, pair in result.items():
        interval = pair["methods"]["vocabulary_mean"]["intervals"]["14"]
        print(name, interval["lower"]["value"], interval["upper"]["value"], interval["strict_winner"])


if __name__ == "__main__":
    main()
