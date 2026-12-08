"""Independently match native quantizer traces, GGUF receipts and captured arrays."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
PROJECTIONS = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**21), b""):
            h.update(chunk)
    return h.hexdigest()


def check(test, issue):
    if not test:
        raise ValueError(issue)


def read(path):
    return json.loads(path.read_bytes())


def trace(log, start, type_counts):
    text = log.read_text(encoding="utf8", errors="replace")
    check("build 13032, commit 845648f8a" in text and "as Q4_0 using 4 threads" in text, str(log))
    lines = re.findall(r"^\[\s*\d+/\s*\d+\]\s+(\S+).*?type =\s*(\w+),\s*(?:converting to\s+(\w+)\s+)?size =", text, re.M)
    types = {name: (dst or source).upper() for name, source, dst in lines}
    check(len(types) == len(lines) and Counter(types.values()) == type_counts, f"Incomplete tensor trace: {log}")
    selected = {f"blk.{block}.{proj}.weight" for block in range(start, start + 4) for proj in PROJECTIONS}
    check({name for name, kind in types.items() if kind == "Q8_0"} == selected, f"Unexpected promotion: {log}")
    overrides = re.findall(r"^llama_tensor_get_type:\s+(\S+)\s+- applying manual override: q4_0 -> q8_0", text, re.M)
    check(len(overrides) == 28 and set(overrides) == selected, f"Incomplete manual override trace: {log}")


def audit(work):
    initial = read(HERE.parent / "records/menus.json")["families"]
    census = work / "census"
    check(not list((census/"temporary-weights").rglob("*.gguf")), "A census GGUF is still present")
    result = {"families": {}, "initial_ggufs_retained": 0, "temporary_ggufs_remaining": 0}
    for family, nblocks in (("smol135", 30), ("qwen05", 24)):
        folder, rec = census/family, census/"quantization"/family
        manifest = read(folder/"manifest.json")["candidates"]
        groups = {b: label for i, label in enumerate(("early", "middle", "late"))
                  for b in range(nblocks*i//3, nblocks*(i+1)//3 - 3)}
        check(set(manifest) == {f"block-{s:02d}" for s in groups}, f"Missing legal start: {family}")
        rows, digest_set = [], set()
        physical = release_bytes = 0
        for start, group in groups.items():
            item = manifest[f"block-{start:02d}"]
            check(item["status"] == "ok", str(item))
            m = read(rec/f"start-{start:02d}.json")
            check(m == read(folder/item["model_receipt"]), f"Different model records: {start}")
            rpath = folder/item["capture_receipt"]
            capture = read(rpath)
            check(sha(folder/item["model_receipt"]) == item["model_receipt_sha256"] and
                  sha(rpath) == item["capture_receipt_sha256"], f"Changed model or capture receipt: {start}")
            digest = m["model_sha256"]
            digest_set.add(digest)
            first = initial[family]["files"][group]
            overlap = start == first["promoted_blocks"][0]
            check((m["family"], m["start"], m["stratum"], m["promoted_blocks"]) ==
                  (family, start, group, list(range(start, start + 4))), str(m))
            check(digest == item["model_sha256"] == capture["model_sha256"] and
                  sha(folder/item["file"]) == item["sha256"] == capture["sha256"], f"Capture binding: {start}")
            check(m["reference_sha256"] == initial[family]["reference_sha256"] and
                  m["model_bytes"] == item["model_bytes"] == first["bytes"] and
                  m["promoted_elements"] == first["promoted_elements"] and
                  m["tensor_payload_bytes"] == first["tensor_payload_bytes"] and
                  m["tensor_types"] == first["tensor_types"] and m["changed_named_tensors_against_anchor"] == 56,
                  f"Model geometry or source mismatch: {family}-{start}")
            check(m["reused_initial_weight"] == overlap and m["temporary"] != overlap, f"Unregistered overlap: {start}")
            log = rec/m["log_file"]
            check(sha(log) == m["log_sha256"], f"Log digest mismatch: {log}")
            trace(log, start, m["tensor_types"])
            if overlap:
                weight = work/"weights"/first["name"]
                check(weight.stat().st_size == m["model_bytes"] and sha(weight) == digest == first["sha256"],
                      f"Original registered weight changed: {weight}")
                result["initial_ggufs_retained"] += 1
            else:
                release_bytes += m["model_bytes"]
            physical += m["model_bytes"]
            rows.append({"start": start, "model_sha256": digest, "log_sha256": m["log_sha256"],
                         "capture_sha256": item["sha256"], "initial_overlap": overlap})
        check(len(digest_set) == len(groups), f"GGUF collision: {family}")
        result["families"][family] = {"legal_starts": len(groups), "physical_gguf_bytes_across_starts": physical,
                                      "released_temporary_gguf_bytes": release_bytes, "verified": rows}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(args.work.resolve())
    if args.output:
        raw = (json.dumps(report, indent=2) + "\n").encode()
        if args.output.exists():
            check(args.output.read_bytes() == raw, "Existing audit differs")
        else:
            with args.output.open("xb") as stream:
                stream.write(raw)
    print({k: len(v["verified"]) for k, v in report["families"].items()})
