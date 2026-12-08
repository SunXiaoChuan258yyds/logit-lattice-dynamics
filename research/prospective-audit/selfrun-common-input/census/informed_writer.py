"""Build the post-reveal informed control from one dense pass through all candidate arrays."""
import argparse
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from menu_code import decode, encode, message_count

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def committed(path, commit):
    relative = path.resolve().relative_to(REPO).as_posix()
    return json.loads(subprocess.check_output(["git", "show", f"{commit}:{relative}"], cwd=REPO))


def array(path, expected_sha):
    raw = path.read_bytes()
    if digest(raw) != expected_sha:
        raise ValueError("Capture binding differs: " + str(path))
    values = np.load(io.BytesIO(raw), allow_pickle=False)
    if values.dtype.str != "<f4" or values.ndim != 2 or values.shape[0] != 24:
        raise ValueError("Unexpected input shape/type: " + str(path))
    return values.astype(np.float64), len(raw)


def publish(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Existing writer output differs: " + str(path))
        return
    with path.open("xb") as stream:
        stream.write(data)


def run(work, out, commit):
    dense_path = work/"census/dense.json"
    revealed = read(dense_path)
    if revealed["prediction_commit"] != commit:
        raise ValueError("The already revealed audit must use the specified forecast commit")
    lock = committed(HERE.parent/"records/packet-lock.json", commit)
    receipt = {"prediction_commit": commit, "dense_audit_sha256": digest(dense_path.read_bytes()), "families": {}}
    for family, blocks in (("smol135", 30), ("qwen05", 24)):
        folder = work/"census"/family
        forecast = committed(HERE/"records"/(family+"-forecast.json"), commit)
        manifest = read(folder/"manifest.json")
        teacher, nteacher = array(work/family/"teacher.npy", lock["families"][family]["teacher_sha256"])
        p = np.exp(teacher - np.max(teacher, axis=1, keepdims=True))
        p /= np.sum(p, axis=1, keepdims=True)
        sizes = [list(range(i*blocks//3, (i+1)*blocks//3-3)) for i in range(3)]
        groups = [[f"block-{i:02d}" for i in starts] for starts in sizes]
        cross_entropy = {}
        candidate_bytes = tokens = forwards = 0
        timings = []
        for name in itertools.chain.from_iterable(groups):
            item = manifest["candidates"][name]
            if item["status"] != "ok" or manifest["array_sha256"][name] != forecast["candidate_sha256"][name]:
                raise ValueError("Missing forecast-bound array: " + name)
            z, count = array(folder/item["file"], forecast["candidate_sha256"][name])
            if z.shape != p.shape:
                raise ValueError("Different vocabulary or rows: " + name)
            # Center each row before both terms of the common-teacher cross entropy.
            z -= np.max(z, axis=1, keepdims=True)
            ce = np.log(np.sum(np.exp(z), axis=1)) - np.sum(p*z, axis=1)
            cross_entropy[name] = math.fsum(ce)/len(ce)
            raw_capture = (folder/item["capture_receipt"]).read_bytes()
            if digest(raw_capture) != item["capture_receipt_sha256"]:
                raise ValueError("Capture receipt changed: " + name)
            docs = json.loads(raw_capture)["documents"]
            candidate_bytes += count
            forwards += len(docs)
            tokens += sum(d["tokens"] for d in docs)
            timings.extend(d["seconds"] for d in docs)
        ordered = sorted(cross_entropy, key=lambda k: (cross_entropy[k], k))
        payload = encode(groups, ordered)
        physical = out / (family + "-informed.bin")
        publish(physical, payload)
        decoded = decode(groups, physical.read_bytes())
        audited = revealed["families"][family]["candidates"]
        ascending = sorted(audited, key=lambda k: (audited[k]["mean"], k))
        if ascending != ordered:
            raise ValueError("Dense CE order disagrees with separately enclosed mean KL order")
        # The independent audit supplies outward KL bounds; require each issued strict
        # menu winner to beat all rivals throughout those enclosures.
        for menu, winner in decoded.items():
            if winner != min(menu, key=ascending.index) or any(
                    audited[winner]["bounds"][1] >= audited[x]["bounds"][0] for x in menu if x != winner):
                raise ValueError(f"Winner fails dense replay or has an unresolved numerical tie: {menu}")
        count = message_count(map(len, groups))
        receipt["families"][family] = {"messages": count, "bits": (count-1).bit_length(),
            "file": physical.name, "bytes": len(payload), "hex": payload.hex(), "sha256": digest(payload),
            "population_menus_verified": len(decoded), "dense_order": ordered,
            "teacher_npy_bytes_read": nteacher, "candidate_npy_bytes_read": candidate_bytes,
            "candidate_files": len(ordered), "candidate_document_forwards_in_source_captures": forwards,
            "candidate_input_tokens_in_source_captures": tokens,
            "sum_candidate_document_forward_seconds_in_source_captures": math.fsum(timings)}
    publish(out/"informed-writer.json", (json.dumps(receipt, indent=2, allow_nan=False)+"\n").encode())
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prediction-commit", required=True)
    args = parser.parse_args()
    run(args.work.resolve(), args.out.resolve(), args.prediction_commit)
