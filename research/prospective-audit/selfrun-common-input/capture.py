"""Run fresh, causal, CPU-only reference and candidate forwards on registered documents."""
import argparse
import ctypes
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys
import time
import uuid

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BASE = REPO.parent
sys.path.insert(0, str(REPO / "experiments"))
from rank_native_api import Model, Runtime
from rank_native_gguf import digest_file

VOCAB = {"smol135": 49152, "qwen05": 151936}
REFERENCES = HERE.parent / "publisher-transfer" / "preflight.json"


def read(path):
    return json.loads(path.read_bytes())


def publish(path, write):
    """Install a finished file; preserve a previous byte-identical result on replay."""
    staging = path.with_name(path.name + "." + uuid.uuid4().hex + ".partial")
    try:
        with staging.open("xb") as stream:
            write(stream)
        if path.exists():
            if digest_file(staging) != digest_file(path):
                raise ValueError(f"Capture conflicts with existing file {path.name}")
        else:
            staging.rename(path)
    finally:
        staging.unlink(missing_ok=True)


def save_json(path, data):
    raw = (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    publish(path, lambda stream: stream.write(raw))


def lexical_digest(model):
    getter = model.api.dll.llama_vocab_get_text
    getter.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    getter.restype = ctypes.c_char_p
    digest = hashlib.sha256()
    for token in range(model.v):
        piece = getter(model.vocab, token)
        if piece is None:
            raise ValueError(f"Missing vocabulary entry {token}")
        digest.update(struct.pack("<I", len(piece)))
        digest.update(piece)
    return digest.hexdigest()


def input_rows(model, docs, family, docs_sha):
    documents, rows = [], []
    for doc in docs:
        tokens = model.tokens(doc["text"])  # add_special=False, parse_special=False
        if len(tokens) < 4 or not all(0 <= i < VOCAB[family] for i in tokens):
            raise ValueError(f"Invalid token IDs in {doc['id']}")
        positions = [len(tokens) - 4, len(tokens) - 2]
        documents.append({
            "id": doc["id"], "text_sha256": hashlib.sha256(doc["text"].encode()).hexdigest(),
            "token_ids": tokens, "ids_i32le_sha256": hashlib.sha256(np.array(tokens, "<i4").tobytes()).hexdigest(),
            "positions0": positions,
        })
        for pos in positions:
            rows.append({"row": len(rows), "doc": doc["id"], "position0": pos, "target_id": tokens[pos + 1]})
    return {
        "family": family, "width": model.v, "documents_sha256": docs_sha,
        "native_vocabulary_length_prefixed_utf8_sha256": lexical_digest(model),
        "documents": documents, "rows": rows,
    }


def capture_model(args, runtime, family_dir, alias, path, wanted_sha, docs, docs_sha, dll_sha):
    start = time.perf_counter()
    run_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    sha = digest_file(path)
    if wanted_sha and sha != wanted_sha:
        raise ValueError(f"Unexpected weight for {alias}")
    rows_path = family_dir / "rows.json"
    out = family_dir / (alias + ".npy")
    receipt = family_dir / (alias + "-capture.json")
    binding = {
        "family": args.family, "alias": alias, "registration": args.registration,
        "documents_sha256": docs_sha, "model_sha256": sha, "llama_dll_sha256": dll_sha,
        "threads": args.threads, "capture_script_sha256": digest_file(Path(__file__)),
        "native_binding_sha256": digest_file(REPO / "experiments/rank_native_api.py"),
    }
    if receipt.exists():
        prior = read(receipt)
        if not all(prior.get(k) == v for k, v in binding.items()):
            raise ValueError(f"Incompatible prior receipt for {alias}")
        if prior["sha256"] != digest_file(out) or prior["rows_sha256"] != digest_file(rows_path):
            raise ValueError(f"Prior capture damaged for {alias}")
        return prior
    # A conservative byte-length bound lets us tokenize with the same (single) loaded model.
    context = max(64, max(len(d["text"].encode()) for d in docs) + 16)
    model = Model(runtime, path, threads=args.threads, context_size=context, embeddings=False, gpu_layers=0)
    try:
        if model.v != VOCAB[args.family]:
            raise ValueError(f"Wrong vocabulary width {model.v}")
        rows = input_rows(model, docs, args.family, docs_sha)
        if alias == "teacher":
            save_json(rows_path, rows)
        elif rows != read(rows_path):
            raise ValueError(f"Vocabulary, token IDs, positions, or labels differ for {alias}")
        # Read the frozen IDs even for candidates whose native tokenization compared equal.
        frozen = read(rows_path)
        matrix = np.empty((len(frozen["rows"]), model.v), dtype="<f4")
        per_document = []
        for i, doc in enumerate(frozen["documents"]):
            tick = time.perf_counter()
            positions = [p + 1 for p in doc["positions0"]]  # native binding uses prefix lengths
            z, _ = model.decode(doc["token_ids"], positions)
            if z.shape != (2, model.v) or z.dtype.str != "<f4" or not np.isfinite(z).all():
                raise ValueError(f"Invalid native output at {alias}/{doc['id']}")
            matrix[2*i:2*i+2] = z
            per_document.append({"id": doc["id"], "tokens": len(doc["token_ids"]),
                                 "seconds": time.perf_counter() - tick})
    finally:
        model.close()
    publish(out, lambda stream: np.save(stream, matrix, allow_pickle=False))
    record = dict(binding, backend="llama.cpp CPU", logits="raw", dtype=matrix.dtype.str,
                  shape=list(matrix.shape), file=out.name, bytes=out.stat().st_size, sha256=digest_file(out),
                  rows_sha256=digest_file(rows_path), weight_bytes=path.stat().st_size,
                  started_utc=run_utc, seconds=time.perf_counter()-start, documents=per_document)
    record["array_sha256"] = {alias: record["sha256"]}
    save_json(receipt, record)
    print(args.family, alias, record["shape"], round(record["seconds"], 2), flush=True)
    return record


def run(args):
    docs = read(args.documents)
    if [d["id"] for d in docs] != [f"doc{i:02d}" for i in range(1, 13)]:
        raise ValueError("Expected registered order doc01 through doc12")
    docs_sha = digest_file(args.documents)
    ref = read(REFERENCES)
    dll_sha = digest_file(args.dll / "llama.dll")
    if dll_sha != ref["dll"]:
        raise ValueError("Runtime does not match the pinned llama.cpp build")
    family_dir = args.work / args.family
    family_dir.mkdir(parents=True, exist_ok=True)
    runtime = Runtime(args.dll)
    if args.stage == "teacher":
        path = args.reference or BASE / "publisher-transfer/weights" / (args.family + "-teacher.gguf")
        capture_model(args, runtime, family_dir, "teacher", path,
                      ref["files"][args.family+"-teacher"]["sha256"], docs, docs_sha, dll_sha)
        return
    if args.candidate_sources is None:
        raise ValueError("Candidates require --candidate-sources")
    sources = read(args.candidate_sources)
    if len(sources) != 3 or any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", n)
                                or n.lower() in {"teacher", "candidates"} for n in sources):
        raise ValueError("Expected three distinct candidate aliases")
    casefold = {name.lower() for name in sources}
    if len(casefold) != len(sources):
        raise ValueError("Aliases must be distinct on case-insensitive filesystems")
    records = {}
    for alias, location in sources.items():
        path = Path(location["path"] if isinstance(location, dict) else location)
        if not path.is_absolute():
            path = args.candidate_sources.parent / path
        wanted_sha = location.get("sha256") if isinstance(location, dict) else None
        records[alias] = capture_model(args, runtime, family_dir, alias, path, wanted_sha,
                                      docs, docs_sha, dll_sha)
    if len({row["model_sha256"] for row in records.values()}) != 3:
        raise ValueError("Duplicate candidate objects")
    save_json(family_dir / "candidates-capture.json", {
        "family": args.family, "rows_sha256": digest_file(family_dir/"rows.json"),
        "array_sha256": {n: r["sha256"] for n, r in records.items()}, "candidates": records,
    })
    # The combined index includes only small receipts and is unnecessary for blind reading.
    save_json(family_dir / "capture.json", {
        "family": args.family, "rows": "rows.json", "rows_sha256": digest_file(family_dir/"rows.json"),
        "teacher": read(family_dir/"teacher-capture.json"), "candidates": records,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["teacher", "candidates"])
    parser.add_argument("family", choices=VOCAB)
    parser.add_argument("--registration", required=True, help="Published preregistration commit")
    parser.add_argument("--documents", type=Path, default=HERE/"documents.json")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--candidate-sources", type=Path, help="JSON mapping alias to path or {path, sha256}")
    parser.add_argument("--work", type=Path, default=BASE/"selfrun-common-input")
    parser.add_argument("--dll", type=Path, default=BASE/"native-cache/bin")
    parser.add_argument("--threads", type=int, choices=[3, 4], default=4)
    run(parser.parse_args())
